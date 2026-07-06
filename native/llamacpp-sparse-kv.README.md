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
(see preconditions below). The op runs single-threaded (`n_tasks=1`) so cross-step
state needs no locking within one context.

Enabled/tuned by env vars (dense when unset):
`RC_KV_TOPK=1 RC_KV_PAGE=32 RC_KV_KFRAC=0.10 RC_KV_RECENT=2 RC_KV_SINK=1 RC_KV_MAINTAIN=1 RC_KV_STATS=1`.

## Apply + build + run

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 72874f559c598b8f89fbb24864868337cf5afb4c      # base the patch was cut against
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

- **Bytes-moved: ~29% of dense at k=.10 (logical). Wall-clock win: NONE yet.** 29%
  is the memory-bound metric that matters (tok/s ≈ bandwidth / bytes-per-token) but
  it is a self-instrumented *logical* K/V element count over RAM-resident data, not
  DRAM traffic, and the op is **single-threaded (`n_tasks=1`) scalar C++** — *slower*
  than ggml's multi-threaded SIMD dense path. A latency win needs a vectorized,
  parallel kernel.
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
- **Correctness: one case, not "accuracy preserved".** A single greedy NIAH decode
  (one needle/value/position, one 0.5B GQA model, `-fa off`) reproduces the dense
  answer `91473`; maintain and rescan are **bit-identical** (proven — monotone
  min/max over an append-only sequence), and both matched dense here (an n=1
  selection outcome, not implied by bound exactness). No perplexity / multi-needle /
  sampling / multi-model.
- Applies only to the clean decode case; all other paths fall back to dense.
