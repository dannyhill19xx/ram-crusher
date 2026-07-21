"""RAM Crusher MVP demo: answer a question whose evidence is buried in a corpus
far larger than the model's context window, on a cheap CPU box, without swapping.

Wires the real layers: [3b] ContextStore + [1] MemoryBudget + [2] WorkingWindow
+ [3a] a stock llama.cpp model as the compute core.

  python -m ramcrusher.cli --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf
"""
import argparse
import ctypes
import os
import sys
import time

import llama_cpp
from calc.ram_crusher_model import ModelProfile
from ramcrusher.store import ContextStore
from ramcrusher.budget import MemoryBudget
from ramcrusher.window import WorkingWindow
from ramcrusher.engine import Engine
from ramcrusher.gguf_meta import read_topology
from ramcrusher.policy import GreedyRankPolicy, KnapsackPolicy

FILLER = (
    "the harbor town exported salt and dried fish to the northern provinces . "
    "mountain weather changes quickly so hikers carry layered clothing . "
    "the library reading room stayed open until midnight during exams . "
    "migratory cranes rest in the wetlands before crossing the desert . "
    "tectonic plates drift a few centimeters each year on average . "
    "coastal lighthouses once burned whale oil to warn passing ships . "
    "the vineyard terraces followed the contour of the southern slope . "
    "bees communicate the direction of flowers through a waggle dance . "
)
NEEDLE = " important fact : the access code for project meridian is 48213 . "
ANSWER = "48213"


def avail_ram():
    """(avail_bytes, total_bytes, load_pct). Windows via GlobalMemoryStatusEx;
    Linux via /proc/meminfo (this repo has otherwise only run cli.py on Windows --
    see native/llamacpp-sparse-kv.README.md's "no Linux box" caveats)."""
    if hasattr(ctypes, "windll"):
        class M(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("tot", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                        ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong),
                        ("e", ctypes.c_ulonglong)]
        m = M(); m.l = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.avail, m.tot, m.load
    meminfo = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, val = line.split(":", 1)
            meminfo[key] = int(val.split()[0]) * 1024   # kB -> bytes
    total = meminfo["MemTotal"]
    avail = meminfo.get("MemAvailable", meminfo["MemFree"])
    load = int(round(100 * (1 - avail / total))) if total else 0
    return avail, total, load


def build_corpus(target_words):
    words_per = len(FILLER.split())
    reps = max(1, target_words // words_per // 2)
    return FILLER * reps + NEEDLE + FILLER * reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--corpus-words", type=int, default=200000)
    ap.add_argument("--chunk-tokens", type=int, default=200)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--ram-frac", type=float, default=0.7)  # fraction of TOTAL RAM (must exceed weights)
    ap.add_argument("--query", default="What is the access code for project meridian?")
    ap.add_argument("--policy", choices=["rank", "knapsack"], default="knapsack")
    # flash-attn is a measured speed win with no quality cost (SPIKE.md phase 4);
    # kv-type f16 is default — q8_0 trades speed for ~2x more context per GB (memory, not speed).
    ap.add_argument("--kv-type", choices=["f16", "q8_0"], default="f16")
    # Architecture params for the KV budget: auto-detected from the GGUF header
    # (block_count / attn-vs-SSM layer split / kv heads / head_dim -- see
    # ramcrusher/gguf_meta.py) unless explicitly overridden here. None = auto.
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--n-attn-layers", type=int, default=None,
                    help="growing-KV layer count for hybrid models (e.g. Qwen3.5/"
                         "Bonsai: 16 attention of 64 total, rest fixed-state SSM)")
    ap.add_argument("--n-kv-heads", type=int, default=None)
    ap.add_argument("--head-dim", type=int, default=None)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4,
                    help="was hardcoded to 8 regardless of actual cores -- oversubscribing "
                         "a smaller box slows decode (measured: ~9x slower on a 4-core box)")
    ap.add_argument("--max-tokens", type=int, default=32,
                    help="reasoning models (e.g. Bonsai's <think>...</think>) can exhaust "
                         "this mid-thought before reaching the answer -- raise it (150-250) "
                         "for those; small non-reasoning models are fine at the default")
    args = ap.parse_args()

    av0, tot, load0 = avail_ram()
    print(f"[env] avail RAM {av0/1e9:.1f} GB, load {load0}% | model {os.path.basename(args.model)}")

    print("[3b] building + indexing corpus...", flush=True)
    corpus = build_corpus(args.corpus_words)
    store = ContextStore(chunk_tokens=args.chunk_tokens, overlap=args.chunk_tokens // 5)
    store.ingest([corpus])
    corpus_words = len(corpus.split())
    print(f"     corpus: {corpus_words:,} words in {len(store):,} chunks")

    print("[3a] loading compute core (llama.cpp)...", flush=True)
    kv = 8 if args.kv_type == "q8_0" else 1   # GGML_TYPE: Q8_0=8, F16=1
    llm = llama_cpp.Llama(model_path=args.model, n_ctx=args.n_ctx, n_threads=args.threads,
                          n_batch=512, flash_attn=True, type_k=kv, type_v=kv, verbose=False)
    count_tokens = lambda s: len(llm.tokenize(s.encode(), add_bos=False))

    def generate(prompt):
        # Use the model's CHAT TEMPLATE (not raw completion): instruct models need it
        # to obey instructions; raw completion makes them ramble (SPIKE.md phase 5).
        r = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}],
                                       max_tokens=args.max_tokens, temperature=0.0)
        return r["choices"][0]["message"]["content"].strip()

    try:
        topo = read_topology(args.model)
    except Exception as e:
        print(f"[1] GGUF topology auto-detect failed ({e}); "
              f"falling back to Qwen2.5-0.5B-shaped defaults unless overridden", file=sys.stderr)
        topo = None

    n_layers = args.n_layers if args.n_layers is not None else (topo.n_layers if topo else 24)
    n_attn_layers = (args.n_attn_layers if args.n_attn_layers is not None
                     else (topo.n_attn_layers if topo else n_layers))
    n_kv_heads = args.n_kv_heads if args.n_kv_heads is not None else (topo.n_kv_heads if topo else 2)
    head_dim = args.head_dim if args.head_dim is not None else (topo.head_dim if topo else 64)
    kv_state_bytes = topo.kv_state_bytes if topo else 0.0

    if topo and topo.is_hybrid:
        print(f"[1] hybrid architecture detected ({topo.architecture}): "
              f"{n_attn_layers}/{n_layers} layers have a growing KV cache, "
              f"rest is fixed-state SSM/DeltaNet (~{kv_state_bytes / 1e6:.1f} MB, constant)",
              flush=True)

    model = ModelProfile(name=os.path.basename(args.model), n_layers=n_layers,
                         n_attn_layers=n_attn_layers, n_kv_heads=n_kv_heads,
                         head_dim=head_dim, dtype_bytes=2.0,
                         weight_bytes=os.path.getsize(args.model),
                         kv_state_bytes=kv_state_bytes)
    # size the never-swap budget against TOTAL RAM (>= weights + KV), not a fraction of free
    budget = MemoryBudget(ram_budget_bytes=tot * args.ram_frac, model=model, headroom_frac=0.1)
    context_cap = args.n_ctx - 64

    print(f"[1] never-swap budget: RAM cap {budget.max_context_tokens():,} tok "
          f"| model context cap {context_cap:,} tok "
          f"-> effective window {min(budget.max_context_tokens(), context_cap):,} tok")

    policy = KnapsackPolicy() if args.policy == "knapsack" else GreedyRankPolicy()
    eng = Engine(store=store, budget=budget, window=WorkingWindow(), generate=generate,
                 count_tokens=count_tokens, k=args.k, context_cap=context_cap, policy=policy,
                 system_prompt="Answer the question using only the text below. "
                               "Reply with just the code.")
    t = time.perf_counter()
    r = eng.answer(args.query)
    dt = time.perf_counter() - t

    # rough corpus-token estimate via a sampled words->tokens ratio
    sample = " ".join(corpus.split()[:2000])
    ratio = count_tokens(sample) / max(1, len(sample.split()))
    corpus_tokens = int(corpus_words * ratio)
    av1, _, load1 = avail_ram()

    print("\n=== RESULT ===")
    print(f"  query          : {args.query}")
    print(f"  answer         : {r.text!r}   ({'CORRECT' if ANSWER in r.text else 'WRONG'})")
    print(f"  corpus tokens  : ~{corpus_tokens:,}")
    print(f"  working window : {r.used_tokens:,} tokens  (kept {r.kept} / dropped {r.dropped} chunks)")
    print(f"  compression    : corpus is ~{corpus_tokens / max(1, r.used_tokens):.0f}x the working window")
    print(f"  within budget  : {r.within_budget}  (never-swap guard held: {r.used_tokens <= r.budget_tokens})")
    print(f"  latency        : {dt:.1f}s   | RAM avail {av0/1e9:.1f}->{av1/1e9:.1f} GB, load {load1}%")


if __name__ == "__main__":
    main()
