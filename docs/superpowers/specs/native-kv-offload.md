# Native KV-page offload — design spec (v1 hot path)

**Status:** three of the four gates are now closed.
1. **Core kernel — implemented in C and parity-tested** (`native/ramcrusher_kv.{h,c}`; `tests/test_native_kv.py` matches `ramcrusher/kvpages.py`).
2. **Selection quality — verified on a REAL model** (`ramcrusher/sparse_attn.py`, `spike/real_model_sparse_kv.py`, [docs](../../real-model-sparse-kv.md)): the kernel drives Qwen2.5-0.5B's decode attention; Quest (top-k+sink+recent) reproduces the dense model's next-token decisions (100% top-1, KL≈0) selecting ~10–25% of KV pages, and a budget-matched StreamingLLM control fails where the needle is distant — isolating query-awareness. (PyTorch, quality-only: it re-reads 100% of the cache, so no bytes/latency saved — that's what the in-graph op below delivers.)
3. **Build platform — PROVEN, not blocked** (`native/build_llamacpp.sh`): llama.cpp builds AND runs from source on this GPU-less box using only `zig` (bundled clang/lld/llvm-ar) + pip `cmake`/`ninja`; the self-built `llama-cli.exe` answered a needle correctly on the real Qwen2.5-0.5B GGUF at ~66 tok/s.
4. **In-graph ggml op — BUILT, correct, with maintained bounds fused** (`native/llamacpp-sparse-kv.patch`, `native/llamacpp-sparse-kv.README.md`). Select-then-gather runs as a `ggml_custom_4d(q,k,v,kq_mask)` op in `build_attn_mha`; the patched `llama-cli` reproduces the dense needle answer on the real Qwen2.5-0.5B GGUF (each query head attending ~10.7% of positions), unsupported cases fall back to dense (audited + guarded over three passes). **(a) maintained bounds — DONE:** fold new tokens O(1)/token (single-threaded, race-free); cut the op's KV bytes moved 68.9%→**29.0% of dense** at k=.10, bit-identical selection to rescan. **GQA-honest:** dense reads KV once per KV head, so the real cost is the *union* of a query group's selections — **18.9%** (GQA dilutes ~1.8×). **(b) NVMe offload — prototyped standalone** in `ramcrusher/kv_offload.py` (1.95% store-read / 1.27% RAM at 128K, parity-tested, Phase 10). **Disk-backed KV cache — DONE (`RC_KV_DISK`):** the KV cache tensors are placed in a writable mmap'd file (mmap/`MapViewOfFile` + `ggml_backend_cpu_buffer_from_ptr` + `ggml_tallocr`, views via `ggml_backend_view_init`); the patched `llama-cli` generates correctly with the KV on disk, and the full stack (disk + sparse + maintained bounds) co-runs → `91473`. Audited (mmap/alloc/fallback sound; fixed pid-namespacing + error-path handle leaks). **What remains to *measure* the capacity win:** explicit **cold-page eviction** (`madvise(DONTNEED)`/`DiscardVirtualMemory`) + an actual **>RAM run** — the file-backing gives the structural property (clean pages reclaim to the file, not swap) but RSS isn't bounded without eviction; a **vectorized/parallel kernel** (op is single-threaded scalar → logical byte reduction, no wall-clock win yet); and hardening the maintain path against context-shift/defrag/SWA (default is rescan, which is immune).

**Key insight from reading the graph (do NOT skip):** a mask applied *after* `kq = ggml_mul_mat(k,q)` saves **zero** bandwidth — ggml already read all of K to compute `kq`. The bandwidth win requires selecting pages from the cheap per-page key **bounds** and **gathering only those K/V pages BEFORE the matmul** (what `ramcrusher_kv.c` does). This is graph restructuring / a custom op, not a mask add.

## Goal
Attend over a KV cache far larger than RAM by loading, per decode step, only the **top-k query-critical pages** (Quest/InfLLM), with cold pages offloaded to NVMe. Turns the bandwidth wall (SPIKE.md) from fatal into adequate for long-context *interactive* decode on cheap hardware — the FEASIBILITY §3 white-space.

## Where it hooks (llama.cpp — confirmed against current master, built here)
- **Attention build:** `llm_graph_context::build_attn_mha` in `src/llama-graph.cpp` — computes `kq = ggml_mul_mat(ctx0, k, q)` then `ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, ...)` (or `ggml_flash_attn_ext`). Insert the **select-then-gather** BEFORE the matmul (see key insight above), not a mask after it.
- **KV mask fill (host-side):** `set_input_kq_mask_impl` in `src/llama-kv-cache.cpp` writes 0 (keep) / −∞ (drop) per KV cell — but it is query-*position* based; query-*value* criticality must be plumbed in (or done in-graph).
- **KV cache:** the unified KV cache stores per-layer K and V (K **post-RoPE** for most archs — page bounds computed on the stored, rotated K, which is fine: Quest scores the cached K directly).

## Data structures (add to the KV cache)
- Partition each layer's KV into **pages** of `P` tokens (e.g. P=128; matches `kvpages.py`).
- Per page, maintain running **`kmin[d]`, `kmax[d]`** over its keys (the cheap Quest summary; O(d) per page, updated on append).
- A **residency map**: which pages are in RAM vs offloaded to NVMe (mmap'd file per layer, or a shared page store).

## Per-decode-step algorithm (per layer)
1. **Criticality** (`ggml` op or CPU pre-pass): for the current query `q`, estimate each page's upper-bound score
   `est[page] = Σ_d ( q[d]·kmax[page,d] if q[d]≥0 else q[d]·kmin[page,d] )`  — identical to `PagedKV.criticality`.
2. **Select top-k** pages by `est` (partial sort; k≈1–2% of pages, tuned).
3. **Load** any selected pages that are offloaded — from the NVMe page store, **prefetched** (overlap the read with the previous layer's compute; the `tiered.prefetch_iter` mechanism ported to a C thread/`io_uring`).
4. **Gather** the top-k pages' K,V into a contiguous scratch buffer and run the **existing** KQ·softmax·(·V) over just those tokens. (Softmax mass is concentrated on the heavy keys → output ≈ full attention, as measured.)
5. Always include **attention-sink** pages (first tokens) + the **recent** window (StreamingLLM) to stabilize.

## C API (already stubbed: `native/ramcrusher.h`)
`rc_open/rc_ingest/rc_answer/rc_close` — the coarse boundary the JVM (`jvm/`) calls. Internally `rc_answer` runs the paged-selection decode above. Weights + KV live off-heap/mmap'd (invisible to any JVM GC).

## Build & bench path
1. Fork llama.cpp; add page bounds + residency to the unified KV cache; add the selection step to the KQV builder behind a flag (`--kv-topk K --kv-page P --kv-offload nvme`).
2. Wrap as `libramcrusher` exposing the extern-C API.
3. Bench: decode tok/s **and** quality (RULER/NoLiMa) vs full attention at N = 128K/1M, on CPU-only and consumer-GPU. Target from the prototype: quality parity at k≈1–2% of pages; tok/s bounded by (weights + top-k·page bytes)/bandwidth, not the full KV.

## Risks / open points
- **RoPE:** page bounds on post-RoPE K are correct for scoring cached keys; verify parity vs full attention numerically (tolerance test, like `test_kvpages`).
- **GQA head layout:** score per KV-head group; gather must respect the GQA mapping.
- **ggml fusion:** the gather + variable-length attention may need a custom op or a masked full-attention over the gathered set; start with a masked path, optimize later.
- **KV-cache management:** integrate with llama.cpp defrag/eviction; pages are the natural unit.
- **Offload latency:** hide it with prefetch (step 3); if the top-k residency misses, fall back to a blocking load (correctness over speed).

## Acceptance
A C++ engineer can start from this: explicit hook points (unified KV cache + KQV builder), the page-bound maintenance, the top-k gather, the NVMe offload+prefetch, the flags, and a bench harness with a quality gate. The expected win is quantified by the prototype (1/32 tokens, 16× fewer bytes at cos 1.000).
