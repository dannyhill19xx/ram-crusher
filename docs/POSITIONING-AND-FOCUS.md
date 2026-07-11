# RAM Crusher — Honest Positioning & Focus (2026-07-10)

Three honest gaps were raised against the project's thesis. This document closes them with a
measured experiment + a skeptical prior-art review (workflow `ramcrusher-priorart-wedge`, 4
web-research scouts + 1 adversarial judge). The conclusion is deliberately unflattering — that
is the point.

---

## Gap 1 — Is the "systems win" real? → **Capacity half MEASURED; interactive-at->RAM still open**

**What we measured NOW** (`spike/over_ram_kv.py`, this box: 16.8 GB RAM, swap-relevant):

| metric | value |
|---|---|
| logical KV served | **21.0 GB** (> physical 16.8 GB → a KV that *cannot* fit in RAM) |
| peak process RSS | **1.04 GB** (bounded to the 1 GB budget) |
| resident pages at end | 238 / 4996 = **4.8 %** |
| evictions / recalls | 14 971 / 10 213 (real query-aware offload traffic) |

A KV **larger than physical RAM was served with the working set held at the budget** — a
resident-all (dense) baseline is *physically impossible* here (OOM on a swap-0 box). This is the
first time the residency property was shown at **true >physical-RAM** (prior spikes ran 1–3 GB
< RAM and only showed page-cache boundedness).

**What is STILL open (honest):**
- This is a **synthetic** KV — it proves the *memory-management mechanism*, not a real model's
  run. Selection **quality** was validated separately at small scale on real Qwen (SPIKE 9/11).
- The **make-or-break proof does NOT exist**: a *real model, interactive latency, at >RAM, no
  swap, vs dense llama.cpp*. CPU prefill of >100k tokens is O(n²) ≈ hours, so this needs a GPU/
  Linux box or a large-KV regime we don't have. The native kernel is still **scalar/single-thread**
  → no wall-clock win yet.
- **Verdict:** the residency mechanism works and is measured >RAM; the *interactive-and-cheap-at->RAM*
  headline remains **projected, not proven**.

---

## Gap 2 — Is any of it novel? → **No systems-research wedge. (Closed, humbling.)**

Skeptical positioning of each headline claim against 2024–2026 prior art:

| RAM Crusher claim | verdict | who already did it |
|---|---|---|
| Query-aware sparse KV / page selection | **solved-by-prior-art** | **Quest** (ICML'24) — the exact per-page min/max→top-k, verbatim; **InfLLM** (NeurIPS'24) added block select + CPU offload + eviction (1M ctx / 26 GB) |
| NVMe KV offload beyond RAM ("VM for the KV") | **solved-by-prior-art** | **KVSwap** (Nov'25), **KVDrive** (SIGMOD'26, GPU/DRAM/NVMe 3-tier), **LMCache** (vLLM), llama.cpp `--slot-save` |
| In-graph select-then-gather + query-aware prefetch | **solved-by-prior-art** | **InfiniGen** (OSDI'24) — speculative query-aware prefetch over offloaded KV |
| Reclaim-to-file, **never swap** (reversible) | **oversold** | **llama.cpp mmap** already reclaims clean pages to file (for weights); **AirLLM** streams 70B on 4 GB (canonical proof naive streaming ≠ interactive) |
| CPU-only + interactive + long-ctx KV >RAM | **partially-open** | nobody occupies the *exact* intersection — but **KVSwap misses it only by using a Jetson GPU, capping at 32K, and batch-throughput** |
| Capacity >RAM **interactively AND cheaply** | **oversold** | FlexGen / ZeRO-Inference / AirLLM are cheap-but-not-interactive; the pairing is precisely the unproven part |

**The decisive finding:** **KVSwap** (arXiv 2511.11907, U. Leeds, Nov 2025) independently
implements essentially the whole RAM Crusher architecture — full KV on disk beyond device RAM +
query-aware "grouped critical KV prediction" + a reuse buffer. So *"nobody owns this"* is false.
It differs from RAM Crusher only by: running on a **Jetson (has a GPU)**, capping at **32K** ctx,
targeting **batch-8 throughput** not single-user interactive, and predicting via **low-rank K**
(ShadowKV-style) rather than Quest min/max.

**Algorithmic novelty is ≈ zero:** the native op is Quest criticality + StreamingLLM's sink+recent
window, copied to a GGML/CPU backend (the repo README says so). The only *unpublished* nuances are
(a) fusing the gather **in-graph in GGML** and (b) **reversible** reclaim via `madvise`/`VirtualUnlock`
— engineering deltas, not a research contribution.

**The one narrowly-defensible technical claim:** *"the first GPU-free / accelerator-free,
commodity-x86 + commodity-NVMe implementation of query-aware sparse KV"* — and **only after** the
make-or-break measurement (Gap 1) exists. As *research* it is thin and implausible for one person
(you'd have to out-engineer a SIMD-multithreaded CPU engine **and** beat KVSwap's accuracy).

**The real moat is the PRODUCT/DATA, not systems research** — a competitor cannot clone it from an
arXiv paper: the **Russian long-context RAG vertical** (RU tokenizer fertility measured ~1.58×,
hybrid BM25+dense retrieval measured recall@3 0.75→1.00, public-content ETL with an ACL/privacy
gate, swappable inproc/llama-server/ollama backend, the whole service in `service/`).

---

## Gap 3 — Five projects for one person → **Focus. (Closed, decision.)**

**KEEP:**
1. **`service/` — the Russian RAG product.** The only cloneable-proof moat; what a customer pays
   for. This is the center of gravity now.
2. **`native/` KV core — RESCOPED as a fast-follower engine**, not novel research. Its job: serve
   the product cheaply on GPU-less CPU boxes, folding in KVSwap / InfiniGen / ik_llama.cpp ideas.
   **First and only gating deliverable:** the make-or-break *>RAM, real-model, interactive, no-swap
   vs dense* measurement. Until that exists, the systems thesis is unproven and the framing must
   stay "engineering to serve the product," not "new systems research."

**SHELVE** (code retained as record; stop investing):
- **`swarm/`** (consistent-hash ring, TLS, HMAC, DiLoCo, Sybil) — a solved, heavily-contested space,
  orthogonal to both the wedge and the RU product; pure scope sprawl with no single-box proof yet.
- **training** (LoRA / MeZO on CPU) — commodity capability, not a differentiator, not on the
  critical path; revisit only if the product demonstrates a concrete domain-adaptation need.
- **JVM / Panama SDK** — premature: binding an unvalidated scalar-kernel engine is polishing a
  foundation that may not hold. Collapse to a thin CLI/HTTP call into `service/`.

---

## What a true innovator does here

Stop selling novelty that isn't there. Own the wedge that is real — **a CPU-cheap engine serving a
Russian RAG product a competitor can't clone** — and do exactly one of two things:
1. Produce the single make-or-break measurement (real model, >RAM, interactive, no-swap, vs dense)
   that would justify the *one* narrow technical claim; **or**
2. Ship the product on a fast-follower engine (llama.cpp/KVSwap-style) and move on.

Everything else is motion, not progress.

**Sources:** Quest (arXiv 2406.10774), InfLLM (2402.04617), InfiniGen (OSDI'24, 2406.19707),
KVSwap (2511.11907), KVDrive (2605.18071), LServe (2502.14866), LMCache, Mooncake (2407.00079),
FlexGen (2303.06865), ZeRO-Inference, AirLLM, KTransformers, PowerInfer (2312.12456), MemGPT
(2310.08560), llama.cpp mmap. Full structured findings: workflow `ramcrusher-priorart-wedge` journal;
experiment: `spike/over_ram_kv.py`.
