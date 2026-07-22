# In-graph query-aware sparse KV — llama.cpp patch

`llamacpp-sparse-kv.patch` adds RAM Crusher's **select-then-gather** attention as
an in-graph custom op to llama.cpp, so a real quantized model reads only the
query-critical KV pages at decode. It is the native realization of the mechanism
validated in PyTorch (`ramcrusher/sparse_attn.py`, `docs/real-model-sparse-kv.md`).

**Verified:** built from source on a GPU-less Windows box with `zig` (see
`build_llamacpp.sh`); on Qwen2.5-0.5B-Instruct-Q4_K_M the patched `llama-cli`
returns the **same needle answer as dense**. Each query head attends only
**~10.7%** (k=.10) / **~24%** (k=.25) of KV positions, and with maintained bounds
the op moves **~29% of the KV bytes dense would** at k=.10 (GQA-honest, below).

## What it does

At a **clean decode step** — `n_tokens==1`, single stream, non-flash, no
MLA/sinks/softcap/attention-bias, F32 mask, **F32 query, F16/F32 KV**, non-ALiBi,
non-GROK, `head_dim==v_head_dim` — `build_attn_mha` routes attention through
`ggml_custom_4d(q, k, v, kq_mask)`. **Every other case (including a quantized KV
cache or an ALiBi model) falls back to dense** — verified: with `-ctk q8_0 -ctv q8_0`
the op does not fire and llama.cpp's dense path handles it. The op:
1. reads `kq_mask` to find the valid KV length,
2. computes each page's Quest criticality from per-page key min/max bounds,
3. selects the top-k pages + the attention-sink page + a recent window,
4. runs streaming-softmax attention over only those pages.

Bound handling has two modes: **rescan (default, always correct)** recomputes each
page's min/max from live K every step (immune to in-place KV mutation and reuse);
**maintain (`RC_KV_MAINTAIN=1`, opt-in)** folds only the new token's key each step
(O(1)/token) — faster but valid ONLY for a single monotonically-growing sequence
(see preconditions below). The per-head attention runs **multi-threaded**
(`n_tasks=MAX`); cross-step bound state is protected by a mutex whose critical
section (the O(1) fold) also acts as a barrier before any thread attends. The
byte-accounting path (`RC_KV_STATS`) self-guards to thread 0 (`if (stats && ith
!= 0) return;`) so its numbers stay exact — `n_tasks=1` would **not** suffice,
since ggml ignores it and threads a custom op with the graph-global count anyway.

Enabled/tuned by env vars (dense when unset):
`RC_KV_TOPK=1 RC_KV_PAGE=32 RC_KV_KFRAC=0.10 RC_KV_RECENT=2 RC_KV_SINK=1 RC_KV_MAINTAIN=1 RC_KV_STATS=1`,
plus **`RC_KV_DISK=<dir>`** to put the KV cache on disk (below) and **`RC_KV_EVICT=1`**
to reclaim cold KV pages each step (needs `RC_KV_DISK` + `RC_KV_MAINTAIN=1`; below).

## Disk-backed KV cache (`RC_KV_DISK=<dir>`)

Independently of the op, `RC_KV_DISK=<dir>` places the KV cache tensors in a
**writable memory-mapped file** on `<dir>` (via `mmap`/`MapViewOfFile` +
`ggml_backend_cpu_buffer_from_ptr` + `ggml_tallocr`, views handled by
`ggml_backend_view_init`) instead of anonymous RAM — so the KV is physically
backed by the storage tier. **Verified:** the patched `llama-cli` generates the
correct needle (`91473`) with a ~384 MiB `rckv_<pid>_0.bin` on disk, and the FULL
stack (`RC_KV_DISK` + `RC_KV_TOPK` + maintained bounds) co-runs correctly (same
`91473`, op stats print together).

**Honest scope — this is plumbing + a structural property, NOT a measured capacity win:**
- **RSS is NOT reduced *here* (in the llama.cpp path).** A `MAP_SHARED` file
  mapping's pages still live in the OS page cache (RAM) until reclaimed; this path
  induces no memory pressure and does no explicit eviction, and the eager
  `buffer_clear(0)` faults every page once at init. No `>RAM` context was run.
- **Eviction is now FUSED into the op (`RC_KV_EVICT`) — mechanism works, process-RSS is regime-bound.**
  Each decode step, in the op's locked barrier region (race-free), the hot set is
  recomputed from the bounds and cold pages across the whole KV allocation (K, and V
  when non-transposed) are reclaimed via `VirtualUnlock`/`madvise(MADV_DONTNEED)`.
  **Measured:** answer `91473` preserved; in-engine **resident KV bounded to ~38% of
  pages** (query-selected hot set), reclaim-to-file calls every step. This fusion is
  **unpublished** (the July-2026 lit sweep: KVSwap/DUAL-BLADE/HillInfer all use explicit
  I/O; `MADV_DONTNEED` isn't in llama.cpp). Because the cache is reversibly disk-backed,
  **eviction adds zero accuracy loss beyond the top-k** (a mis-evicted page faults back).
  **Honest negative:** process RSS did **not** measurably drop at 0.5B/8k — (1) KV
  (~96 MB) is a minority of ~1 GB process RSS (weights dominate — the same KV-minority
  regime as wall-clock), and (2) Windows `VirtualUnlock`'s working-set trim is fragile
  under continuous re-access (the isolated `spike/mmap_evict_rss.py` shows it releases
  **89%** of a 512 MB mapping when pages are *not* re-touched — RSS +537 → +61 MB, data
  intact from file — but decode churn re-faults before the OS grants relief). POSIX
  `madvise(MADV_DONTNEED)` actively frees + re-faults from file (untested — no Linux box).
  The process-RSS payoff is the **large-KV regime** (long ctx / big model) + hysteresis;
  built and correct here, not demonstrable at 0.5B on Windows. **No `>RAM` run** was done.
- **The structural property (real, in-principle):** because the KV is *file*-backed,
  under pressure the OS reclaims its **clean** pages back to the file — **not to
  swap** (the F3 cliff for anonymous memory). But dirty (recently-written) KV pages
  still cost NVMe write-back, and the OS — not the app — decides what to reclaim, so
  "no swap" ≠ "no I/O" and the working-set bound only holds with query-aware touch
  (`RC_KV_MAINTAIN=1`; the rescan default re-reads all K and faults every page back).
- **Prototype limits:** the mapping/handles + the on-disk file are leaked for process
  lifetime (fine for `llama-cli`; a server would accumulate them — needs unlink +
  eviction). Realising a measured bounded-RAM `>RAM` context needs explicit cold-page
  eviction + a real `>RAM` run.

## Verified compatible with current llama.cpp + Qwen3.5/Bonsai-27B hybrid arch (2026-07-21)

Checked whether this patch (cut against `72874f55...`) still applies to **current**
llama.cpp, motivated by PrismML's Bonsai-27B release (`general.architecture=qwen35`
in its GGUF, confirmed via a header-only range-fetch — no full weight download):
a 64-layer hybrid, **16 classic-attention + 48 Gated-DeltaNet** (SSM-style fixed
state, doesn't grow with context), quantized to `GGML_TYPE_Q1_0`/`Q2_0`.

- `LLM_ARCH_QWEN35` + `GGML_TYPE_Q1_0`/`Q2_0` are **already in mainline** (verified
  in the llama.cpp vendored inside `llama-cpp-python==0.3.34`, released 2026-07-12) —
  **no PrismML fork needed** to load Bonsai's weights.
- `git apply` / `patch -p1` of this patch against that vendored tree succeeds with
  only line-offset shifts, no rejects.
- **Full `cmake --build` succeeded** (`-DLLAMA_CURL=OFF -DGGML_NATIVE=OFF`, target
  `llama-app`) — the patched `llama-graph.cpp`/`llama-kv-cache.cpp` compile clean
  against the current codebase, not just text-apply. `strings` on the resulting
  `libllama.so` confirms both the patch's env vars (`RC_KV_TOPK`, `RC_KV_KFRAC`,
  `RC_KV_MAINTAIN`, ...) and the `qwen35`/`qwen35moe` arch-name literals are
  present in the compiled binary.
- **Runtime, on the REAL model (`Bonsai-27B-Q1_0.gguf`, 3.8 GB, downloaded and run —
  not simulated):** the op **does fire** on qwen35's 16 attention layers —
  `RC_KV_STATS=1` prints real selectivity numbers (33–36% attended per query head,
  46–53% KV bytes moved vs dense at a nominal `RC_KV_KFRAC=0.10`, over a ~250-260
  token context; higher than the 10.7%/29% measured on Qwen2.5-0.5B because the
  sink+recent-window floors are a bigger fraction of a *short* context — same
  mechanism, different regime). The 48 DeltaNet layers are untouched by the op
  (as expected — they don't call `build_attn_mha`), so only 16/64 layers have a
  growing KV to sparsify in the first place: a smaller share of the model benefits
  than on a fully-dense model.
- **Correctness — measured, with an honest caveat this repo's earlier (Qwen2.5-0.5B,
  non-reasoning, greedy) spike did NOT have to face:** on the same NIAH prompt
  (`important fact: the access code for project meridian is 48213`), dense decode
  and the sparse-KV-patched decode **both correctly retrieve/state `48213`**
  (dense states it explicitly mid-reasoning at `-n 150/200`; sparse states it
  directly as the final answer at `-n 16/40`) — but, unlike the earlier spike,
  **the two decodes are NOT byte-identical**, even at `--temp 0 --seed 42`. Bonsai
  is a *reasoning* model (`<think>...</think>` chain-of-thought); a sparse
  attention selection that isn't a strict superset of dense's attended set can
  perturb early logits enough to send greedy decoding down a different (still
  factually correct, here) reasoning path — the classic autoregressive
  butterfly effect, not a bug in the op. **Practical honest reading:** the op's
  correctness guarantee ("same answer as dense") demonstrated on Qwen2.5-0.5B does
  NOT automatically transfer to reasoning models — verify per-model, not just
  per-architecture, before trusting sparse-KV output on a CoT model.

## Apply + build + run

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 72874f559c598b8f89fbb24864868337cf5afb4c      # base the patch was cut against
# (verified 2026-07-21 to ALSO apply + compile clean against current master /
#  the llama.cpp vendored in llama-cpp-python==0.3.34 — see note above)
git apply /path/to/ram-crusher/native/llamacpp-sparse-kv.patch
# build with zig (no MSVC/cmake needed beyond pip): see ram-crusher/native/build_llamacpp.sh
ZIG=$(command -v zig) LLAMA_CPP=$PWD sh /path/to/ram-crusher/native/build_llamacpp.sh

RC_KV_TOPK=1 RC_KV_KFRAC=0.10 RC_KV_STATS=1 \
  ./build/bin/llama-cli -m qwen2.5-0.5b-instruct-q4_k_m.gguf -f niah.txt \
  -st --no-display-prompt --temp 0 -n 8 -fa off
# -> same answer as dense; stderr reports attention selectivity ~10.7%
```
`-fa off` forces the non-flash path. Stats at exit (k=.10, RC_KV_MAINTAIN=1,
~5 decode steps over an ~1.9k-token context):
```
bounds=MAINTAINED (opt-in; fold new tokens)
per-query-head selectivity: 10.7% of positions attended (logical)
KV bytes moved vs dense   : 29.0% = union-of-selected-pages(18.9%) + bound-fold(10.0%)
(dense = KV cache read once per KV head; GQA dilutes sparsity across a query group)
```
Read precisely (these are **logical element read-counts over RAM-resident K/V**,
not DRAM traffic; "dense" is the analytical KV-cache-read-once baseline):
- **10.7% selectivity** = positions a *single* query head attends.
- **29.0% KV bytes moved** is the honest bandwidth figure: dense reads the KV cache
  **once per KV head** (GQA broadcast), so the op must move the **union** of pages
  selected across a KV head's 7 query heads — **18.9%** (GQA dilutes the 10.7% by
  ~1.8×) — plus the **bound-fold (10.0%)**, a one-time prefill fold amortized over
  this short (~5-token) generation (→ lower with more tokens; at k=.25 → union 43.9%).
- **Maintained bounds are the win:** `RC_KV_MAINTAIN=0` (rescan all K every step)
  gives **68.9%** (bound-fold 50%); maintaining brings it to **29.0%** (bound-fold
  10%). Both give the **same answer** (incremental min/max is bit-identical to
  rescan → identical selection).

## Honest scope (what this is and is NOT)

- **Wall-clock: measured, still slower than dense — and the reason is the regime, not
  just the kernel.** MEASURED decode on 0.5B / ~6k ctx: dense **33 t/s**, sparse op
  **9.9 t/s** (the per-head attention is now multi-threaded — `n_tasks=MAX`, the cheap
  bound-fold serialized under a mutex that acts as a barrier; this recovered the op
  from 4.3 → 9.9 t/s, ~2×, answer unchanged). Still **~3.3× slower**. Two causes: (a)
  residual scalar/per-element f16 inner loops + custom-op dispatch overhead (a full
  SIMD kernel would help); (b) **fundamentally, at 0.5B/6k the KV cache is a *minority*
  of per-token bytes (weights dominate), so by the memory-bound law tok/s ≈ bandwidth /
  bytes-per-token, KV-sparsity's tok/s ceiling is small *regardless of kernel***. The
  wall-clock win from KV sparsity is a **large-KV regime** (long context / bigger model,
  where KV ≳ weights). Accounting (byte-moved %) runs single-threaded so it stays exact.
- **GQA dilutes query-aware sparsity.** One query head attends 10.7% of positions,
  but dense reads the KV once per *KV* head, so the honest cost is the **union** of
  the 7 grouped heads' selections — 18.9% at k=.10 (~1.8×). A real limitation of
  per-query-head selection under grouped-query attention.
- **RAM residency NOT reduced (slightly increased).** KV stays in llama.cpp's in-RAM
  buffer; maintained bounds *add* a small per-layer buffer. Holding a *>RAM* context
  needs the KV physically **offloaded to NVMe** — prototyped standalone
  (`ramcrusher/kv_offload.py`: 1.95% store-read / 1.27% RAM at 128K), NOT fused here
  (needs a disk-backed KV cache in llama.cpp; see the spec).
- **Maintain preconditions (else silently wrong — stale bounds):** maintained bounds
  equal a rescan ONLY if already-folded K cells never change. Violated by **RoPE
  context-shift, KV defrag, SWA eviction, cross-sequence context reuse** — the reset
  guards (shrink / dim-change) do not detect these → `RC_KV_MAINTAIN=1` would select
  on stale bounds → wrong pages → silent divergence (no crash). **Default is rescan,
  which is immune** (recomputes from live K). Bound state is process-global keyed by
  layer only → single-context prototype, not safe across concurrent/reused contexts.
- **Correctness: single greedy needle, but across 3 model scales.** A single greedy
  NIAH decode reproduces the dense answer `91473` on **0.5B, 3B, AND 7B** GGUFs
  (selectivity ~11%, bytes-moved ~30% at all three — so not a small-model artifact);
  maintain and rescan are **bit-identical** (proven). Still n=1 per model (one
  needle/value/position, `-fa off`); no perplexity / multi-needle / sampling.
- Applies only to the clean decode case; all other paths fall back to dense.
