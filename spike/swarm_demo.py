"""Real multi-PROCESS swarm demo: peers run as separate OS processes serving over
real TCP; a coordinator fans a query out to them, applies the [2] policy under
budget, and answers with the real llama model. The needle lives on exactly ONE
remote peer, proving it is fetched over the network.

  # coordinator (launches peer subprocesses itself):
  python -m spike.swarm_demo
  # a peer (launched by the coordinator):
  python -m spike.swarm_demo peer <port> <shard_idx> <nshards> <words> <needle:0|1>
"""
import os
import subprocess
import sys
import time
import urllib.request

FILLER = ("the harbor town exported salt and dried fish to the northern provinces . "
          "coastal lighthouses once burned whale oil to warn passing ships . ")
NEEDLE = " important fact : the access code for project meridian is 48213 . "
QUERY = "What is the access code for project meridian?"
BASE_PORT = 8791
N_PEERS = 3
WORDS_PER_PEER = 12000


def run_peer(port, shard, nshards, words, needle):
    from ramcrusher.store import ContextStore
    from ramcrusher.net import PeerServer
    reps = max(1, words // len(FILLER.split()))
    text = FILLER * reps + (NEEDLE if needle else "")
    store = ContextStore(chunk_tokens=200, overlap=40)
    store.ingest([text], source=f"peer{shard}")
    print(f"[peer{shard}] serving :{port} with {len(store)} chunks"
          f"{' (HAS NEEDLE)' if needle else ''}", flush=True)
    PeerServer(store, port=port).serve_forever()


def wait_healthy(url, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def coordinator():
    import llama_cpp
    from calc.ram_crusher_model import ModelProfile
    from ramcrusher.net import DistributedStore
    from ramcrusher.budget import MemoryBudget
    from ramcrusher.window import WorkingWindow
    from ramcrusher.engine import Engine
    from ramcrusher.policy import KnapsackPolicy

    model_path = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    needle_peer = 1
    procs, urls = [], []
    for i in range(N_PEERS):
        port = BASE_PORT + i
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "spike.swarm_demo", "peer", str(port), str(i),
             str(N_PEERS), str(WORDS_PER_PEER), "1" if i == needle_peer else "0"]))
        urls.append(f"http://127.0.0.1:{port}")
    try:
        print(f"launched {N_PEERS} peer processes; waiting for health...", flush=True)
        for u in urls:
            if not wait_healthy(u):
                print(f"peer {u} did not come up"); return
        print("all peers healthy. Fanning out query over real TCP.\n", flush=True)

        llm = llama_cpp.Llama(model_path=model_path, n_ctx=4096, n_threads=8,
                              n_batch=512, flash_attn=True, verbose=False)
        count = lambda s: len(llm.tokenize(s.encode(), add_bos=False))
        gen = lambda p: llm.create_completion(prompt=p, max_tokens=12, temperature=0.0,
                                              stop=["\n"])["choices"][0]["text"].strip()
        model = ModelProfile("qwen0.5b", n_layers=24, n_kv_heads=2, head_dim=64,
                             dtype_bytes=2.0, weight_bytes=os.path.getsize(model_path))
        store = DistributedStore(urls)
        eng = Engine(store=store, budget=MemoryBudget(2e9, model, headroom_frac=0.1),
                     window=WorkingWindow(), generate=gen, count_tokens=count, k=8,
                     context_cap=4032, policy=KnapsackPolicy(),
                     system_prompt="Answer using only the text below. Reply with just the code.")
        t = time.perf_counter()
        r = eng.answer(QUERY)
        dt = time.perf_counter() - t
        print("=== RESULT ===")
        print(f"  query   : {QUERY}")
        print(f"  answer  : {r.text!r}   ({'CORRECT' if '48213' in r.text else 'WRONG'})")
        print(f"  needle lived on peer{needle_peer}; retrieved over TCP + answered in {dt:.1f}s")
        print(f"  kept {r.kept}/{r.kept + r.dropped} chunks, window {r.used_tokens} tok, "
              f"within budget {r.within_budget}")
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "peer":
        _, _, port, shard, nshards, words, needle = sys.argv
        run_peer(int(port), int(shard), int(nshards), int(words), needle == "1")
    else:
        coordinator()
