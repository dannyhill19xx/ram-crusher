"""Does adding more (virtual) compute threads add throughput? Measure it.

Virtual threads / task frameworks are a CONCURRENCY abstraction — great for
I/O-bound work (many waits multiplexed onto few cores). Compute-bound matmul
(the core of training) is bounded by the hardware's arithmetic throughput:
cores x clock x SIMD. Oversubscribing threads cannot exceed that ceiling and
usually hurts (context switches, cache contention). This benchmark times a
fixed matmul workload across thread counts to show the saturation.
"""
import os
import time
import torch

M = 2048
FLOPS_PER_MATMUL = 2 * M ** 3          # ~1.7e10
REPS = 20
A = torch.randn(M, M)
B = torch.randn(M, M)


def gflops(n_threads):
    torch.set_num_threads(n_threads)
    C = A @ B                          # warm up / allocate
    t = time.perf_counter()
    for _ in range(REPS):
        C = A @ B
    dt = time.perf_counter() - t
    return REPS * FLOPS_PER_MATMUL / dt / 1e9, dt


def main():
    print(f"logical CPUs: {os.cpu_count()} | matmul {M}x{M}, {REPS} reps "
          f"({REPS*FLOPS_PER_MATMUL/1e9:.0f} GFLOP total)\n")
    print(f"{'threads':>8} {'GFLOP/s':>9} {'time s':>8}  note")
    peak = 0.0
    for n in [1, 2, 4, 8, 16, 32]:
        gf, dt = gflops(n)
        peak = max(peak, gf)
        note = ""
        if n > 8 and gf < peak * 0.98:
            note = "<- oversubscription: MORE threads, LESS throughput"
        print(f"{n:>8} {gf:>9.1f} {dt:>8.2f}  {note}")
    print(f"\npeak ~{peak:.0f} GFLOP/s. Adding threads beyond the physical cores does NOT")
    print("add FLOP/s -> scheduling tricks cannot beat the arithmetic ceiling.")


if __name__ == "__main__":
    main()
