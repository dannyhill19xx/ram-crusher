# Generational, liveness-aware KV collector — a "GC for the context"

**Idea (from a design conversation):** like a modern generational GC, in a long
session drop the parts of the context that no longer have "live references."

**Files:** [`ramcrusher/gc_collector.py`](../ramcrusher/gc_collector.py),
[`spike/gc_collector.py`](../spike/gc_collector.py),
[`tests/test_gc_collector.py`](../tests/test_gc_collector.py) (7 tests).

## The mapping (and the honest caveat)

LLM context has **no hard reference graph** — "liveness" can't be proven by
reachability the way a JVM GC does. So this is a generational tiered **cache**
collector with *estimated* liveness, and "collection" is **reversible**:

| Java GC | here | honest note |
|---|---|---|
| roots / reachability | H2O accumulated attention + recency + explicit pins | an *estimate*, not proof |
| young gen | recent window + attention-sink page | **hard-protected** (never evicted) |
| survivors | high-liveness pages | **soft**: evicted *last* (liveness order), not hard-pinned |
| tenured / slow tier | cold pages → NVMe (`ShardStore`); key bounds stay in RAM | recallable via Quest selection |
| minor GC | evict coldest eligible when resident > budget (never swap — F3) | pre-evict keeps resident ≤ budget |
| major GC / compaction | **lossy** summarization of a cold run | different (lossy) contract |

The only failure mode of a wrong liveness estimate is a **quality dip** (a needed
but mis-ranked page stays on disk), never a crash — that's why eviction is
reversible (recall on re-selection), not a hard free.

## What was measured (real Qwen2.5-0.5B attention, head 0, budget = 40% of pages)

Per layer: does the collector's attention output beat a **sink+recent-only
baseline** (StreamingLLM: no query-aware cold pages)? The gain isolates the
collector's cold-page recall. Cosine vs full attention, sampled *after* eviction begins.

```
layer  peak<=budget  evict/recall  cold@end  baseline  collector   gain
  0        True         131/95        36       1.000     0.926    -0.073
  4        True        345/309        36       1.000     0.999    -0.001
  8        True          44/8         36       0.957     0.983    +0.026
 12        True        181/145        36       1.000     0.989    -0.011
 16        True          61/25        36       0.979     0.989    +0.010
 20        True          41/5         36       0.966     0.984    +0.018
 23        True          36/0         36       0.875     0.962    +0.088
```

**Findings:**
1. **Never-swap held on every layer** (resident pages ≤ budget throughout;
   asserted in code). The core invariant is robust.
2. **Head-dependent value — the honest core result.** Where the head is
   local/recency (layers 0, 4, 12; baseline ≈ 1.000) the recent window already
   suffices, so the collector adds only **churn** (layer 4: 345 evict / 309 recall
   = thrashing) and can even *hurt* (layer 0: −0.073). Where the head is
   **retrieval-ish** (layers 23, 8, 20; baseline < 1.0) query-aware collection
   **recovers the distant needed pages** — layer 23: 0.875 → **0.962 (+0.088)**
   with **36 evict / 0 recall** = clean generational separation, no thrash.
3. **Churn ratio (recall/evict) diagnoses fit:** low churn (layer 23: 0/36) = the
   collector keeps the right pages by liveness; high churn (layer 4: 309/345) =
   diffuse head, the collector fights itself. So the collector should be applied
   *selectively* (per-head), or its churn tolerated.

## Honest limits

- **"budget" is a LOGICAL resident-page cap, not a measured RSS bound.** Per-page
  key bounds for *all* pages stay in RAM (grow with context); evicted shards are
  files the OS may cache. No process RSS was measured. Requires `budget ≥ sink+young`.
- **Estimated liveness, reversible collection** — a mis-ranked needed page is a
  quality dip, recalled on demand, not a crash.
- **One head/prompt per cell, cosine (lenient).** The generational *concentration*
  metric is reported as a per-page attention **rate** (liveness ÷ steps-available),
  excluding the force-selected sink/young pages, to remove the causal-availability
  bias — but it's still a single-prompt estimate.
- **Not wired into a model's decode loop** — this is a KV-attention-layer
  prototype composing the pieces (Quest bounds = liveness, `ShardStore` = tenured
  tier, budget = never-swap). It unifies [1]+[2]+[3b] under one policy; production
  wiring (into the in-graph op / disk-backed cache) + per-head gating is future work.

## Per-head gating (`ramcrusher/head_gate.py`)

Since the collector helps retrieval heads but churns/hurts local ones, apply it
**selectively**. The gate signal is **`outside_recent_mass`** — the fraction of a
head's attention mass outside the sink+recent window (accumulable online during a
dense warmup at ~zero cost). Across 70 (layer,head) points / 5 layers of
Qwen2.5-0.5B: the gate↔collector-gain correlation is a **moderate r=+0.42** pooled
(a single layer's +0.93 is a 2-KV-cluster artifact), and the link is
near-definitional (collector selection ⊇ recent-only). What matters is the
**policy**: gating (collector on gate≥0.05 heads, recent-only else) reaches
aggregate cos-vs-full **0.976 — tying/beating collector-everywhere (0.969)** while
running the collector on **47/70 heads** and cutting evict/recall **events ~in half**
— it *beats* collector-everywhere by skipping the local heads the collector
degrades. Honest: cosine is lenient, fidelity sampled at filler positions,
"events" are logical (not measured RSS/IO); the online gate is faithful only during
a dense warmup, then the decision freezes.

## Reproduce

```bash
python -m pytest tests/test_gc_collector.py tests/test_head_gate.py -q
PYTHONIOENCODING=utf-8 python -m spike.gc_collector          # needs the HF 0.5B
PYTHONIOENCODING=utf-8 python -m spike.head_gate             # per-head gating, 5-layer sweep
```
