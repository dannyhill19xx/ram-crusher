"""3a demo: query-aware sparse attention over an OFFLOADED KV cache.

A large KV (8192 tokens) is split into pages, and the pages are offloaded to disk
(ramcrusher.tiered.ShardStore). Per query we score page criticality (Quest),
load ONLY the top-k pages from disk (via prefetch_iter, overlapping I/O), and
attend over just those tokens. We show: top-k attention ~ full attention while
reading a fraction of the bytes; recent-k / random-k page selection miss the
needle. This is the v1 inference hot path (FEASIBILITY §3) prototyped end-to-end.
"""
import os
import numpy as np
from ramcrusher.kvpages import PagedKV
from ramcrusher.tiered import ShardStore, prefetch_iter

N, D, PAGE = 8192, 64, 128
ROOT = "models/_kvpages"


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    rng = np.random.default_rng(0)
    K = (rng.standard_normal((N, D)) * 0.3).astype(np.float32)
    V = rng.standard_normal((N, D)).astype(np.float32)
    q = rng.standard_normal(D).astype(np.float32)
    needle = 5000
    K[needle] = q * 3.0                       # the one key the query should attend to
    V[needle] = np.ones(D, np.float32) * 5.0
    kv = PagedKV(K, V, PAGE)
    full = kv.attend_full(q)
    page_bytes = PAGE * D * 4 * 2             # K+V float32 per page
    print(f"KV: {N} tokens, {kv.npages} pages x {PAGE} tok ({page_bytes/1024:.0f} KB/page); "
          f"needle in page {needle // PAGE}\n")

    print(f"{'selection':16} {'pages':>5} {'tokens':>7} {'KB read':>8} {'cos vs full':>11}")
    for k in (2, 4, 8):
        approx = kv.attend(q, k)
        print(f"{'top-k (Quest)':16} {k:>5} {kv.tokens_touched(k):>7} {k*page_bytes/1024:>8.0f} {cos(full, approx):>11.3f}")
    # baselines that ignore the query
    recent = kv.attend_pages(q, list(range(kv.npages - 4, kv.npages)))
    randp = kv.attend_pages(q, rng.choice(kv.npages, 4, replace=False).tolist())
    print(f"{'recent-4':16} {4:>5} {4*PAGE:>7} {4*page_bytes/1024:>8.0f} {cos(full, recent):>11.3f}")
    print(f"{'random-4':16} {4:>5} {4*PAGE:>7} {4*page_bytes/1024:>8.0f} {cos(full, randp):>11.3f}")

    # ---- offload path: pages live on disk; load only the top-k ----
    store = ShardStore(ROOT)
    for i in range(kv.npages):
        blkK = K[i * PAGE:(i + 1) * PAGE]; blkV = V[i * PAGE:(i + 1) * PAGE]
        store.put(f"p{i}", blkK.tobytes() + blkV.tobytes())
    k = 4
    top = kv.topk_pages(q, k)
    loaded = {}
    for key, data in prefetch_iter([f"p{i}" for i in top], store.get, max_ahead=2):
        i = int(key[1:]); rows = min((i + 1) * PAGE, N) - i * PAGE
        arr = np.frombuffer(data, np.float32).reshape(2, rows, D)
        loaded[i] = (arr[0], arr[1])
    idx = np.concatenate([np.arange(i * PAGE, min((i + 1) * PAGE, N)) for i in top])
    Kt = np.concatenate([loaded[i][0] for i in top]); Vt = np.concatenate([loaded[i][1] for i in top])
    s = Kt @ q; s -= s.max(); w = np.exp(s); w /= w.sum(); out = w @ Vt
    read_kb = sum(store.size(f"p{i}") for i in top) / 1024
    total_kb = sum(store.size(f"p{i}") for i in range(kv.npages)) / 1024
    print(f"\noffloaded attend (top-{k} loaded from disk): cos vs full = {cos(full, out):.3f}")
    print(f"  read {read_kb:.0f} KB of {total_kb:.0f} KB total  ({total_kb/read_kb:.0f}x less moved)")
    for i in range(kv.npages):
        try: os.remove(store._path(f"p{i}"))
        except OSError: pass


if __name__ == "__main__":
    main()
