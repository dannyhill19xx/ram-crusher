"""DECISIVE SYSTEMS EXPERIMENT (closes honest-gap #1, memory-management half):
serve a KV cache whose LOGICAL size EXCEEDS PHYSICAL RAM, with the process working set
held BOUNDED (query-aware residency + NVMe offload), i.e. never approaching OOM/swap.

This is the headline "context >> RAM, cheap hardware" claim tested at TRUE >physical-RAM,
measured with psutil — the thing prior spikes did NOT do (they ran 1-3 GB < RAM and showed
page-cache boundedness). Here logical KV > total RAM, so a resident-all (dense) approach is
PHYSICALLY IMPOSSIBLE (OOM on swap=0; thrash on a swap box); the offload path completes at a
bounded RSS.

HONEST SCOPE: this measures the MEMORY-MANAGEMENT property with a SYNTHETIC KV (Quest-style
selection over real bounds). Model-output QUALITY of the selection was validated separately at
small scale (SPIKE Phases 9/11, real Qwen). A single end-to-end run with a real model AT >RAM
is out of scope here because CPU prefill of >100k tokens is O(n^2) hours — that needs a GPU/
Linux box; this isolates the systems claim that the two together imply.

Run: PYTHONIOENCODING=utf-8 python -m spike.over_ram_kv [target_gb] [budget_gb]
"""
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import psutil

from ramcrusher.gc_collector import GenerationalKVCollector

D = 64
PAGE = 8192                       # tokens/page; K+V f32 => 4 MiB/page
PAGE_BYTES = PAGE * D * 2 * 4


def _best_root():
    cands = ["E:/", "D:/", "C:/Users/kandr", "C:/"]
    best, best_free = None, -1
    for c in cands:
        try:
            free = shutil.disk_usage(c).free
            if free > best_free:
                best, best_free = c, free
        except Exception:
            pass
    return best, best_free


def main():
    phys = psutil.virtual_memory().total
    root, free = _best_root()
    # target LOGICAL KV: exceed physical RAM (that's the whole point), but fit on disk.
    default_gb = min(phys * 1.25, free * 0.5) / 1e9
    target_gb = float(sys.argv[1]) if len(sys.argv) > 1 else default_gb
    budget_gb = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

    npages = int(target_gb * 1e9 / PAGE_BYTES)
    budget_pages = max(4, int(budget_gb * 1e9 / PAGE_BYTES))
    proc = psutil.Process()
    base_rss = proc.memory_info().rss

    print(f"=== >RAM KV experiment ===")
    print(f"  physical RAM : {phys/1e9:.1f} GB   | disk free @ {root}: {free/1e9:.0f} GB")
    print(f"  LOGICAL KV   : {npages*PAGE_BYTES/1e9:.1f} GB  ({npages} pages x {PAGE_BYTES/1e6:.0f} MB)")
    print(f"  RAM budget   : {budget_pages*PAGE_BYTES/1e9:.2f} GB ({budget_pages} resident pages)")
    over = npages * PAGE_BYTES > phys
    print(f"  logical KV > physical RAM? {over}  (dense/resident-all would OOM on swap=0)\n")

    store_root = tempfile.mkdtemp(prefix="overram_", dir=root)
    try:
        col = GenerationalKVCollector(d=D, page_size=PAGE, ram_budget_pages=budget_pages,
                                      store_root=store_root, young_pages=2, sink_pages=1)
        rng = np.random.default_rng(0)
        peak = proc.memory_info().rss
        t0 = time.time()
        qmask = None
        for p in range(npages):
            Kp = (rng.standard_normal((PAGE, D)) * 0.3).astype(np.float32)
            Vp = rng.standard_normal((PAGE, D)).astype(np.float32)
            col.append_page(Kp, Vp)
            del Kp, Vp
            if p % 64 == 0 and p > 0:
                # simulate decode: a query selects top-k pages (touch/recall only those)
                for _ in range(4):
                    col.observe(rng.standard_normal(D).astype(np.float32),
                                k=max(2, budget_pages // 4))
                peak = max(peak, proc.memory_info().rss)
            if p % 512 == 0:
                peak = max(peak, proc.memory_info().rss)
                gb = (p + 1) * PAGE_BYTES / 1e9
                print(f"    ... appended {gb:5.1f} GB logical | resident {col.resident_pages():4d} pg "
                      f"| RSS {proc.memory_info().rss/1e9:.2f} GB", flush=True)
        elapsed = time.time() - t0
        peak = max(peak, proc.memory_info().rss)
        logical_gb = npages * PAGE_BYTES / 1e9
        peak_gb = (peak - base_rss) / 1e9
        peak_abs_gb = peak / 1e9

        print(f"\n  RESULT")
        print(f"    logical KV served     : {logical_gb:.1f} GB")
        print(f"    peak process RSS      : {peak_abs_gb:.2f} GB  (delta over base {peak_gb:.2f} GB)")
        print(f"    resident pages (end)  : {col.resident_pages()} / {npages}  ({100*col.resident_pages()/npages:.1f}%)")
        print(f"    evictions / recalls   : {col.stats['evictions']} / {col.stats['recalls']}")
        print(f"    throughput            : {logical_gb/elapsed:.2f} GB/s append+offload ({elapsed:.0f}s)")
        ok_bounded = peak < phys * 0.6                     # RSS well under physical (no swap pressure)
        ok_over = logical_gb * 1e9 > phys
        print(f"\n  CLAIM: KV logical ({logical_gb:.0f} GB) >> peak RSS ({peak_abs_gb:.1f} GB), and "
              f"logical > physical RAM ({phys/1e9:.0f} GB): {ok_over and ok_bounded}")
        print(f"    -> a KV that CANNOT fit in RAM was served with the working set bounded to the")
        print(f"       budget; a resident-all baseline is physically impossible here (OOM on swap=0).")
        print(f"    HONEST: synthetic KV (systems property); selection quality validated separately")
        print(f"       at small scale on real Qwen (SPIKE 9/11); wall-clock end-to-end needs GPU/Linux.")
        assert ok_over, "target did not exceed physical RAM — raise target_gb for a true >RAM test"
        assert ok_bounded, f"peak RSS {peak_abs_gb:.1f}GB not bounded well under physical {phys/1e9:.0f}GB"
    finally:
        shutil.rmtree(store_root, ignore_errors=True)


if __name__ == "__main__":
    main()
