# Phase 1 — Engine gate (interactive decode at KV > RAM). Honest results, 2026-07-15

**Goal (standalone-product roadmap, Phase 1):** prove the engine differentiator — long-context
decode on a GPU-less CPU box where the KV cache would OOM a dense engine — is *interactive*, not
just *possible*. Box: Intel i7-1165G7 (Tiger Lake, AVX-512), 16.8 GB RAM, NVMe, thermally throttled
laptop. Model: Qwen2.5-3B q4_k_m. Harnesses: `spike/kv_kernel_bench.py` (RAM-fitting, compute-bound),
`spike/over_ram_ceiling.py` (Win32 Job-Object RAM ceiling = swap=0 OOM proxy). All numbers measured,
interleaved best-of-N to survive laptop throttling.

## Root cause found
The sparse-KV attention op (`llama-graph.cpp`, fork at `~/lc`) was compiled **`-O3` only — no SIMD**,
while every GGML kernel gets AVX2+FMA+F16C. The op ran baseline SSE2 with *software* fp16→fp32. That,
not disk I/O, was most of the RAM-fitting decode gap.

## Levers (RAM-fitting, compute-bound; -c 8192, ~1.7k n_kv)
| step | change | disk decode | gap vs dense |
|---|---|---|---|
| baseline | op `-O3` only | 3.9 t/s | 2.41× |
| Lever A | op TU given AVX2+FMA+F16C (`set_source_files_properties`) | 7.1 t/s | 1.68× |
| Lever B | hand-written AVX2+F16C intrinsics for dot / criticality / V-accumulate | **9.9 t/s** | **1.39× (PASS ≤1.5×)** |

→ the op is ~2.5× faster. Gate passes up to ~4k context.

## Honest negative: literal "≤1.5× vs dense" fails at long context (RAM-fitting)
At 9k tokens: dense ~9.7 t/s, disk ~3.4 t/s → **2.8×, FAIL**. Diagnosed, not guessed:
- NOT eviction — evict-off gives the same ~3.0 t/s.
- NOT next-page latency — `_mm_prefetch` gave 0 gain (KV fits in RAM → scattered reads are cache hits).
- **Fundamental:** dense reads KV *contiguously* (bandwidth-optimal, HW-prefetcher-friendly, GGML's
  tuned matmul); sparse *gathers scattered pages* + per-head `partial_sort`. Sparse does ~7× fewer MACs
  yet loses, because on CPU at RAM-fitting sizes dense is memory-bandwidth-optimal. This matches the
  literature — query-aware sparse KV wins on GPU / at contexts far beyond RAM, not on CPU when RAM fits.

**Conclusion:** "≤1.5× vs dense when RAM fits" is the wrong gate — dense *should* win there. The
engine's differentiator is **capacity + interactivity at KV > RAM, where dense OOMs.** Gate reframed
to that (owner decision, 2026-07-15).

## Reframed gate — PROVEN (make-or-break, 3.4 GB commit ceiling)
| config | under 3.4 GB ceiling | decode |
|---|---|---|
| DENSE (committed KV) | **OOM — exit 0xC0000005, no answer** | — |
| DISK-BACKED (file-mapped KV + sparse + evict) | **SURVIVES, correct needle** | 3.1 t/s |

Dense cannot run at all at this KV size on this RAM; disk-backed serves the correct answer. Capacity +
correctness at >RAM: **clean PASS on a real model.**

## Interactivity at >RAM — real but modest; honestly I/O-bound
The >RAM decode is bound by **serialized NVMe page-fault latency** (~thousands of small faults/token),
not compute — so the compute SIMD win doesn't transfer here. Levers that DO apply to the fault path:
| step | >RAM decode |
|---|---|
| prior scalar baseline | ~2.6 t/s |
| + async `PrefetchVirtualMemory` (batch-fault selected pages) | 2.9 t/s |
| + larger KV page (`RC_KV_PAGE=64`, fewer/larger faults) | **3.1 t/s** |

~19% better, still ~3 t/s: usable for async Q&A, not snappy chat. Getting >RAM genuinely *fast* needs a
bigger change — cross-layer async fault pipelining (prefetch next layer's pages during this layer's
compute), bigger pages traded against selection precision, or faster storage. Not attempted here.

## Verdict
- **Capacity at >RAM (dense OOMs, we survive + correct): PROVEN.** The core differentiator holds.
- **Compute kernel: 2.5× faster (measured).** Real, banked; helps every RAM-fitting long context.
- **Interactive *speed* at >RAM: 3.1 t/s** — a capacity/batch mode, not yet snappy; the remaining
  bottleneck is NVMe-fault latency, addressable only by an async-I/O redesign.

Accuracy held (needle recalled) across all surviving runs. Engine source changes live in the `~/lc`
fork (`src/CMakeLists.txt` op ISA flags; `src/llama-graph.cpp` SIMD helpers + async prefetch) —
uncommitted pending review.
