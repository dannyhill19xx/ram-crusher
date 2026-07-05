"""Method-C phase 3: needle-in-a-haystack THROUGH the RAM Crusher engine.

Contrast with phase 2 (raw model NIAH): there the memoryless model collapsed to
0% at 4K. Here the FULL system ([3b] retrieve -> [1] budget -> [2] pack -> model)
should keep high accuracy even when the corpus is far larger than the window and
regardless of needle position — because retrieval surfaces the needle chunk into
the bounded window, removing positional bias. Run with FREE RAM.
"""
import argparse
import os
import time

import llama_cpp
from calc.ram_crusher_model import ModelProfile
from ramcrusher.store import ContextStore
from ramcrusher.budget import MemoryBudget
from ramcrusher.window import WorkingWindow
from ramcrusher.engine import Engine

FILLER = ("the harbor town exported salt and dried fish to the northern provinces . "
          "mountain weather changes quickly so hikers carry layered clothing . "
          "coastal lighthouses once burned whale oil to warn passing ships . ")
NEEDLE = " important fact : the access code for project meridian is 48213 . "
ANSWER = "48213"
QUERY = "What is the access code for project meridian?"


def corpus_with_needle(target_words, depth):
    total = FILLER * max(1, target_words // len(FILLER.split()))
    words = total.split()
    pos = int(len(words) * depth)
    injected = " ".join(words[:pos]) + NEEDLE + " ".join(words[pos:])
    return injected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--sizes", default="50000,200000")
    ap.add_argument("--depths", default="0.0,0.5,1.0")
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()

    llm = llama_cpp.Llama(model_path=args.model, n_ctx=args.n_ctx, n_threads=8,
                          n_batch=512, verbose=False)
    count_tokens = lambda s: len(llm.tokenize(s.encode(), add_bos=False))
    generate = lambda p: llm.create_completion(prompt=p, max_tokens=12, temperature=0.0,
                                               stop=["\n"])["choices"][0]["text"].strip()
    model = ModelProfile(name="qwen0.5b", n_layers=24, n_kv_heads=2, head_dim=64,
                         dtype_bytes=2.0, weight_bytes=os.path.getsize(args.model))

    sizes = [int(x) for x in args.sizes.split(",")]
    depths = [float(x) for x in args.depths.split(",")]
    print(f"{'corpus_words':>12} {'depth':>6} {'window_tok':>10} {'ratio':>7} {'ok':>3}  answer", flush=True)
    n_ok = n = 0
    for sz in sizes:
        for dp in depths:
            store = ContextStore(chunk_tokens=200, overlap=40)   # overlap avoids boundary splits
            store.ingest([corpus_with_needle(sz, dp)])
            budget = MemoryBudget(ram_budget_bytes=2 * 10**9, model=model, headroom_frac=0.1)
            eng = Engine(store=store, budget=budget, window=WorkingWindow(), generate=generate,
                         count_tokens=count_tokens, k=args.k, context_cap=args.n_ctx - 64,
                         system_prompt="Answer using only the text below. Reply with just the code.")
            r = eng.answer(QUERY)
            ok = ANSWER in r.text.replace(",", "").replace(" ", "")
            n_ok += ok; n += 1
            words = len(corpus_with_needle(sz, dp).split())
            print(f"{words:>12,} {dp:>6.2f} {r.used_tokens:>10,} "
                  f"{words / max(1, r.used_tokens):>6.0f}x {('Y' if ok else '.'):>3}  {r.text[:24]!r}",
                  flush=True)
    print(f"\nRAM Crusher NIAH accuracy: {n_ok}/{n} = {100*n_ok/n:.0f}%  "
          f"(vs raw RWKV phase-2: 0% at >=4K)", flush=True)


if __name__ == "__main__":
    main()
