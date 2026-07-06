# Native KV-page offload — design spec (v1 hot path)

**Status:** the **core kernel is now implemented in C and parity-tested** — `native/ramcrusher_kv.{h,c}` (build with `native/build.sh` via `zig cc`; `tests/test_native_kv.py` verifies it matches `ramcrusher/kvpages.py` to float tolerance — same pages selected, same top-k & full attention). So the novel algorithm is real, compiled native code, not just Python. **What remains** is wiring this kernel into a llama.cpp fork's attention graph (below) so it runs on a real model's decode hot path. The algorithm is validated in Python too (`spike/kvpages_demo.py`: full-attention quality at 1/32 tokens, 16× fewer bytes).

## Goal
Attend over a KV cache far larger than RAM by loading, per decode step, only the **top-k query-critical pages** (Quest/InfLLM), with cold pages offloaded to NVMe. Turns the bandwidth wall (SPIKE.md) from fatal into adequate for long-context *interactive* decode on cheap hardware — the FEASIBILITY §3 white-space.

## Where it hooks (llama.cpp)
- **KV cache:** `llama_kv_cache_unified` stores per-layer K and V (K stored **post-RoPE** for most archs — page bounds must be computed on the stored, rotated K, which is fine: Quest scores the cached K directly).
- **Attention build:** the KQV computation in the graph builder (`llm_build_kqv` / `build_attn`). Today it computes scores over *all* cached tokens. The change: insert a **page-selection step** before the full KQ·softmax·(·V).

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
