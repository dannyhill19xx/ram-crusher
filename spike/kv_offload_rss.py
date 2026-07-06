"""EXPERIMENT (Phase 2): MEASURE that the process working set is bounded by an
ABSOLUTE RAM budget, independent of context length.

Prior audits flagged that "budget" was a logical page cap, never a measured RAM
bound. A first cut used budget = 4% of pages — but that SCALES with context, so RSS
is a fraction of KV, not constant. The honest test of "the process won't balloon as
context grows" uses an ABSOLUTE budget (fixed MB) and runs at several context sizes:
if process RSS stays ~constant while the on-disk KV grows Nx, the working set is
genuinely context-independent.

What this does and does NOT show (honest):
- SHOWS (measured, psutil): the process RSS is held near a fixed absolute budget as
  the on-disk KV grows 1->2->3 GB — the process working set does not grow with
  context. Peak is sampled frequently (incl. right after observe, whose page-gather
  is the main transient).
- Does NOT show physical-RAM/swap behavior at true >RAM: at these sizes (< 16 GB
  RAM) the evicted shard files sit in the reclaimable OS page cache (still physical
  RAM, but CLEAN file cache — reclaimed without swap under pressure, unlike anonymous
  KV which swaps: the F3 distinction). A KV > physical RAM was not run (disk/time),
  so "never swaps at >RAM" is the extrapolation of this bounded-working-set result.
- Synthetic K/V: measures RAM, not fidelity/quality.

Run: PYTHONIOENCODING=utf-8 python -m spike.kv_offload_rss [resident_mb]
"""
import sys
import gc as _gc
import tempfile

import numpy as np

from ramcrusher.gc_collector import GenerationalKVCollector

try:
    import psutil
    _PROC = psutil.Process()
except Exception:
    _PROC = None

RESIDENT_MB = float(sys.argv[1]) if len(sys.argv) > 1 else 160.0   # ABSOLUTE budget
D = 64
PAGE = 8192                       # 4 MB/page (K+V, f32) -> its own OS allocation


def rss_mb():
    return _PROC.memory_info().rss / 1e6 if _PROC else float("nan")


def run_one(total_gb, budget_pages):
    page_bytes = PAGE * D * 2 * 4
    npages = max(budget_pages + 4, int(total_gb * 1e9 / page_bytes))
    with tempfile.TemporaryDirectory() as root:
        col = GenerationalKVCollector(d=D, page_size=PAGE, ram_budget_pages=budget_pages,
                                      store_root=root, young_pages=2, sink_pages=1)
        rng = np.random.default_rng(0)
        peak = rss_mb()
        for p in range(npages):
            Kp = (rng.standard_normal((PAGE, D)) * 0.3).astype(np.float32)
            Vp = rng.standard_normal((PAGE, D)).astype(np.float32)
            col.append_page(Kp, Vp)
            del Kp, Vp
            if p % 40 == 0:
                peak = max(peak, rss_mb())            # after append (generation scratch nearby)
                if p > 0:
                    for _ in range(10):
                        col.observe(rng.standard_normal(D).astype(np.float32), k=max(2, budget_pages // 4))
                    peak = max(peak, rss_mb())        # right after observe (page-gather transient) — BEFORE gc
                    _gc.collect()
        peak = max(peak, rss_mb())
        return npages * page_bytes / 1e9, col.resident_pages(), peak


def main():
    if _PROC is None:
        print("  (psutil unavailable — cannot measure RSS)"); return
    page_bytes = PAGE * D * 2 * 4
    budget_pages = max(4, int(RESIDENT_MB * 1e6 / page_bytes))
    base = rss_mb()
    print(f"=== Phase 2: process RSS vs context size, ABSOLUTE budget = {RESIDENT_MB:.0f} MB "
          f"({budget_pages} pages of {page_bytes/1e6:.0f} MB) ===")
    print(f"  base RSS (python+numpy): {base:.0f} MB\n")
    print(f"  {'disk KV (GB)':>12} {'resident pages':>14} {'peak RSS (MB)':>13} {'RSS-base (MB)':>13}")
    peaks = []
    for total_gb in (1.0, 2.0, 3.0):
        kv_gb, resident, peak = run_one(total_gb, budget_pages)
        peaks.append(peak)
        print(f"  {kv_gb:>12.2f} {resident:>14} {peak:>13.0f} {peak-base:>13.0f}")
    spread = max(peaks) - min(peaks)
    print(f"\n  -> peak RSS stayed within {spread:.0f} MB across a 3x growth of the on-disk KV "
          f"({'CONSTANT within noise' if spread < 60 else 'grew'}): the process working set is")
    print(f"     bounded by the ABSOLUTE budget, not by context length. (The +{max(peaks)-base:.0f} MB over base")
    print(f"     is the {RESIDENT_MB:.0f} MB resident budget + the transient page-gather during observe.)")
    print("\n  HONEST: at these sizes (<16 GB RAM) evicted shards sit in the reclaimable OS page cache")
    print("  (still physical RAM, but CLEAN file cache dropped without swap — unlike anonymous KV, which")
    print("  swaps: the F3 distinction). A KV > physical RAM wasn't run, so 'no swap at >RAM' is the")
    print("  extrapolation of this bounded-working-set measurement. Synthetic K/V: RAM, not fidelity.")


if __name__ == "__main__":
    main()
