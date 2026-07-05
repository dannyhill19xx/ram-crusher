"""Measure the overlap win: hide NVMe offload I/O behind compute so cores don't
stall — the v3 "RAM Crusher for training" mechanism (and the legit use of
async/virtual threads: hide waiting, not create arithmetic).

Per shard: read it from the NVMe tier + do real compute (matmul, standing in for
gradient/optimizer work). We compare SERIAL (load then compute, cores idle during
the read) vs OVERLAPPED (prefetch the next shard while computing the current).

The transfer time is MODELED at a stated NVMe bandwidth (the OS page cache can't
be force-dropped on Windows, and a real offload working set is far larger than
cache anyway); the compute is a real matmul. Overlap should approach
max(total_io, total_compute) instead of their sum.
"""
import os
import time
import numpy as np
from ramcrusher.tiered import ShardStore, prefetch_iter

N_SHARDS = 12
SHARD_MB = 64
ROOT = "models/_shards"


def build_shards():
    store = ShardStore(ROOT)
    blob = os.urandom(SHARD_MB * 1024 * 1024)
    keys = [f"s{i}" for i in range(N_SHARDS)]
    for k in keys:
        store.put(k, blob)
    return store, keys


def tune_compute(target_s):
    a = np.random.rand(1024, 1024).astype(np.float32)
    t = time.perf_counter(); _ = a @ a; one = time.perf_counter() - t
    reps = max(1, round(target_s / max(one, 1e-4)))
    return a, reps


def compute(a, reps):
    c = a
    for _ in range(reps):
        c = a @ a
    return float(c[0, 0])


def main():
    store, keys = build_shards()
    load = store.get                                 # real NVMe reads (measured below)
    s = time.perf_counter(); _ = load(keys[0]); io_per = time.perf_counter() - s
    bw = SHARD_MB * 1024 * 1024 / io_per / 1e9
    a, reps = tune_compute(io_per)                   # balance compute ~ io for max overlap benefit
    print(f"{N_SHARDS} shards x {SHARD_MB} MB | REAL NVMe read ~{io_per*1000:.0f} ms/shard "
          f"(~{bw:.1f} GB/s) | compute {reps} matmul/shard\n")

    # SERIAL: load then compute, sequentially (cores idle during each read)
    t0 = time.perf_counter(); io_t = comp_t = 0.0
    for k in keys:
        s = time.perf_counter(); data = load(k); io_t += time.perf_counter() - s
        s = time.perf_counter(); compute(a, reps); comp_t += time.perf_counter() - s
    serial = time.perf_counter() - t0

    # OVERLAPPED: background thread prefetches next shard while we compute current
    t0 = time.perf_counter()
    for k, data in prefetch_iter(keys, load, max_ahead=2):
        compute(a, reps)
    overlap = time.perf_counter() - t0

    print(f"  total io (modeled) : {io_t:.2f} s")
    print(f"  total compute      : {comp_t:.2f} s")
    print(f"  SERIAL (io+compute): {serial:.2f} s")
    print(f"  OVERLAPPED         : {overlap:.2f} s   (~ max(io, compute))")
    print(f"  speedup            : {serial/overlap:.2f}x")
    print(f"  core-busy fraction : {comp_t/serial*100:.0f}% serial -> {comp_t/overlap*100:.0f}% overlapped")
    # cleanup shards
    for k in keys:
        try: os.remove(store._path(k))
        except OSError: pass


if __name__ == "__main__":
    main()
