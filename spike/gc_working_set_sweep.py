"""Backlog #11: WASTE's working-set rule, measured against `GenerationalKVCollector`.

Motivation. On 2026-07-30 the scouting round pulled one rule from WASTE (sqliteai/waste,
Apache-2.0): *a tier cache smaller than one step's working set has a hit rate of zero, not
"a low hit rate" — so budgets belong in whole multiples of the working set.* The 2026-07-07
RSS spike in this project was already traced to a fractional budget, so the rule is not
theoretical here. `ramcrusher/kv_offload.py` has no mutable resident-page budget (residency
= bounds + hot; deterministic), so the object under test is `GenerationalKVCollector`.

The analogous "working set per step" for the collector is
    W = sink_pages + young_pages + k
i.e. the union of forced-resident (sink + young) and query-selected top-k pages that must
all be resident during a single `observe`. If `ram_budget_pages < W` the collector must
recall then evict inside a single step, or fail loud.

Method — isolated by construction. Fixed sink=1, young=2, k=3 so W = 6 exactly. Corpus is
`n_pages` pages of deterministic random keys with a small set of Q="hot" pages carrying a
dominant-direction key each; the query stream cycles through the Q topics with a small
tail of novel queries. Locality is real (revisits happen at a bounded interval), so any
"hit" is emergent — the liveness signal earned it, we did not force it.

For each budget in {4, 5, 6, 7, 8, 10, 12, 16}:
- construct a fresh collector on the same corpus and stream (same seed → same picks)
- run T=200 observes
- report per-step recalls, evictions, and the page hit rate

Hit rate is defined against non-protected picks, because sink/young are held by design and
would inflate the number for free. If WASTE's rule holds for us, hit rate should be ≈0
across every budget < W and then rise smoothly above W. If it holds only weakly, the drop
will be graceful and we owe the negative result on record.

Run: PYTHONIOENCODING=utf-8 python -m spike.gc_working_set_sweep [<n_pages>]
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from ramcrusher.gc_collector import GenerationalKVCollector


D = 32
PAGE = 16
SINK = 1
YOUNG = 2
K = 3
TOPICS = 6                  # revisit set
NOVEL_EVERY = 5             # every Nth query is a fresh random direction
SEED = 20260801


def build_corpus(n_pages):
    """Deterministic random K/V, plus a strong needle in each of TOPICS home pages so a
    matching query reliably selects that page. Home pages spread across the corpus so
    they can't all sit in the sink/young zones."""
    rng = np.random.default_rng(SEED)
    n = n_pages * PAGE
    K_all = (rng.standard_normal((n, D)) * 0.3).astype(np.float32)
    V_all = rng.standard_normal((n, D)).astype(np.float32)
    # place TOPICS home pages evenly across the middle band so none is in
    # sink (pg 0) or young (last YOUNG pages); those are protected regardless.
    lo, hi = SINK, n_pages - YOUNG
    home_pages = np.linspace(lo, hi - 1, TOPICS, dtype=int).tolist()
    # each topic gets a random axis; its home page carries a dominant key in that direction
    axes = rng.standard_normal((TOPICS, D)).astype(np.float32)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    for t, pg in enumerate(home_pages):
        # dominant key: axis * 3.0 so it beats the ~0.3-scale noise
        K_all[pg * PAGE] = axes[t] * 3.0
    return K_all, V_all, home_pages, axes


def build_stream(axes, n_steps, rng):
    """Query stream: cycle through TOPICS in round-robin, occasionally novel."""
    stream = []
    for i in range(n_steps):
        if i % NOVEL_EVERY == 0:
            q = rng.standard_normal(D).astype(np.float32)
        else:
            t = i % TOPICS
            q = axes[t] * 3.0                       # aligned with topic t's needle
        stream.append(q)
    return stream


def run_budget(n_pages, budget, stream, K_all, V_all, protected_ids):
    """Return per-step counters for one budget."""
    tmp = Path(tempfile.mkdtemp(prefix="gc_ws_"))
    try:
        gc = GenerationalKVCollector(
            d=D, page_size=PAGE, ram_budget_pages=budget, store_root=str(tmp),
            young_pages=YOUNG, sink_pages=SINK)
        gc.append_tokens(K_all, V_all)              # residency capped at budget-1 during append
        rec_before = 0
        ev_before = 0
        picks_total = 0                             # non-protected picks (denominator)
        recalls_total = 0
        crashed_step = None
        for i, q in enumerate(stream):
            r0 = gc.stats["recalls"]
            e0 = gc.stats["evictions"]
            try:
                gc.observe(q, k=K)
            except AssertionError as exc:
                crashed_step = (i, str(exc))
                break
            # count picks (excluding protected) to make hit rate honest:
            # rerun the selection deterministically to know which pages were the picks.
            # (observe() has already updated liveness, but selection is a pure function
            # of the current bounds and the query, and we only need it for accounting.)
            kmin = np.stack(gc.kmin); kmax = np.stack(gc.kmax)
            qp = np.where(q >= 0, q, np.float32(0.0))
            qn = np.where(q < 0, q, np.float32(0.0))
            est = kmax @ qp + kmin @ qn
            sel = set(np.argsort(est)[::-1][:K].tolist())
            picks = sel - protected_ids            # only the non-protected picks count
            picks_total += len(picks)
            recalls_total += (gc.stats["recalls"] - r0)
        # final steady-state accounting
        stats = dict(gc.finalize_stats())
        stats["picks_total"] = picks_total
        stats["recalls_total"] = recalls_total
        stats["crashed_step"] = crashed_step
        return stats
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    n_pages = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    if n_pages < SINK + YOUNG + K + 2:
        print(f"need n_pages >= {SINK + YOUNG + K + 2} to have real eviction pressure")
        sys.exit(2)
    W = SINK + YOUNG + K
    print(f"gc_collector, d={D}, page={PAGE}, sink={SINK}, young={YOUNG}, k={K}")
    print(f"working set W = sink + young + k = {W}")
    print(f"corpus: n_pages={n_pages}, topics={TOPICS} home pages, stream=200 observes\n")

    K_all, V_all, home_pages, axes = build_corpus(n_pages)
    rng = np.random.default_rng(SEED + 1)
    stream = build_stream(axes, n_steps=200, rng=rng)

    # protected page ids at the *end* of append: sink 0..SINK-1, young n_pages-YOUNG..n_pages-1
    protected_ids = set(range(SINK)) | set(range(n_pages - YOUNG, n_pages))

    budgets = [4, 5, 6, 7, 8, 10, 12, 16]
    print(f"{'budget':>7}{'W?':>4}{'observes':>10}{'recalls':>10}"
          f"{'picks':>8}{'hit rate':>10}{'evictions':>11}{'note':>16}")
    print("-" * 76)

    rows = []
    for b in budgets:
        if b > n_pages:
            continue
        s = run_budget(n_pages, b, stream, K_all, V_all, protected_ids)
        rel = "<W" if b < W else ("=W" if b == W else ">W")
        crash = s["crashed_step"]
        observes = crash[0] if crash else len(stream)
        picks = s["picks_total"]
        recalls = s["recalls_total"]
        hit_rate = 1.0 - (recalls / picks) if picks else float("nan")
        note = "CRASH first step" if crash and crash[0] == 0 else (
               f"CRASH step {crash[0]}" if crash else "")
        print(f"{b:>7}{rel:>4}{observes:>10}{recalls:>10}"
              f"{picks:>8}{hit_rate:>10.3f}{s['evictions']:>11}{note:>16}")
        rows.append((b, rel, observes, recalls, picks, hit_rate, s["evictions"], note))

    # summary interpretation
    print()
    below = [r for r in rows if r[1] == "<W" and not r[7].startswith("CRASH")]
    at_w = [r for r in rows if r[1] == "=W"]
    above = [r for r in rows if r[1] == ">W"]
    crashed = [r for r in rows if r[7].startswith("CRASH")]
    if crashed:
        print(f"budgets that hit the invariant assert: {[r[0] for r in crashed]}  "
              f"(observe crashes when budget < W = {W})")
    if at_w:
        b, _, _, _, _, hr, evs, _ = at_w[0]
        print(f"at W ({b}): hit_rate={hr:.3f}, evictions={evs}  <- floor without headroom")
    if above:
        print("above W:")
        for b, _, _, _, _, hr, evs, _ in above:
            print(f"  budget={b:>2}: hit_rate={hr:.3f}, evictions={evs}")


if __name__ == "__main__":
    main()
