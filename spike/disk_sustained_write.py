"""Does this box's NVMe degrade under the write load our tiering design creates?

Two different things get called "disk degradation" and only one of them matters here:

- **Endurance (wear).** Computed from our own measured KV sizes: ~56 KB of KV per token means
  16.5 GB/day at 10 tok/s over an 8-hour day, or 66 GB/day at 4x write amplification. Against this
  drive's 300 TBW rating that is 12-50 years. Not the binding constraint, and worth stating so
  plainly rather than worrying about it.
- **Sustained-write collapse.** A consumer TLC drive absorbs writes into a fast SLC cache; once
  that is full, write speed drops to direct-to-TLC — often by 3-5x. THAT is what would hit a
  KV-offload tier: an eviction burst or a long prefill writes gigabytes, and if the cliff is inside
  our working range then the offload path gets several times slower exactly when it is busiest.
  This is a property of the device, not of our code, so it has to be measured per box.

Writes ~4 GB and removes it (about 0.0013% of a 300 TBW rating — negligible), reporting throughput
over time so the cliff, if any, is visible.

Run: python -m spike.disk_sustained_write [drive_root] [gigabytes]
"""
import os
import sys
import time

CHUNK = 64 * 1024 * 1024


def probe(root, total_gb=4):
    path = os.path.join(root, "rc_slc_probe.bin")
    total = int(total_gb * 1024 ** 3)
    buf = os.urandom(CHUNK)
    rates = []
    print(f"sustained write probe: {total_gb} GB in {CHUNK // (1024 * 1024)} MB chunks -> {path}")
    try:
        # buffering=0 + fsync per chunk: measure the DEVICE, not the OS page cache. Without the
        # fsync the first gigabytes land in RAM and the cliff is invisible.
        with open(path, "wb", buffering=0) as fh:
            written = 0
            while written < total:
                t0 = time.perf_counter()
                fh.write(buf)
                os.fsync(fh.fileno())
                dt = time.perf_counter() - t0
                written += CHUNK
                rates.append(CHUNK / dt / 1e6)
                if (written // CHUNK) % 8 == 0:
                    print(f"  {written / 1e9:>5.2f} GB  {rates[-1]:>7.0f} MB/s", flush=True)
    finally:
        if os.path.exists(path):
            os.remove(path)
    return rates


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "E:\\"
    gb = float(sys.argv[2]) if len(sys.argv) > 2 else 4
    rates = probe(root, gb)
    if len(rates) < 16:
        print("too few samples to judge")
        return
    head = sum(rates[:8]) / 8
    tail = sum(rates[-8:]) / 8
    worst = min(rates)
    print()
    print(f"first 512 MB avg : {head:>7.0f} MB/s")
    print(f"last  512 MB avg : {tail:>7.0f} MB/s")
    print(f"worst chunk      : {worst:>7.0f} MB/s")
    drop = 100 * (1 - tail / head) if head else 0
    verdict = ("SLC cache exhausted — the offload tier will be this slow during a burst"
               if tail < 0.7 * head else "no cliff within this write volume")
    print(f"=> sustained-write change: {drop:+.0f}%  ({verdict})")


if __name__ == "__main__":
    main()
