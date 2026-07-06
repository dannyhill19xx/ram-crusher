# RAM Crusher — Architecture

**A CPU-primary "LLM Memory OS": three algorithmic families composed as four layers so a cheap box answers over a corpus far larger than its RAM/context window — without swapping.**

- **Status:** engineering contract, derived from [FEASIBILITY.md](FEASIBILITY.md) + [SPIKE.md](SPIKE.md). Guides the MVP→v1→v2 build.
- **Prime directive (from spike finding F3):** the manager optimizes to a **RAM + bandwidth budget**; the hard cliff is **RAM→swap**, not RAM→NVMe. Never trigger swap.

---

## 1. Why layers, not a choice

The spike proved no single family suffices on cheap hardware:

- **Dense attention** — 100% recall at ≤8K, but decode falls 53→24 tok/s as KV grows and it swaps on a 16 GB box.
- **Memoryless (RWKV)** — flat ~24 tok/s and never swaps, but recall collapses (40%→0%) — the "Repeat After Me" ceiling.

So the families are **complementary layers**, each answering a different question:

| Layer | Family | Answers | Responsible for | Spike/feasibility basis |
|---|---|---|---|---|
| **[3b] Semantic store** | 3 (external memory: MemGPT/RAG) | *What* of the huge corpus to bring into the window | Long-term "disk": corpus → retrievable semantic chunks; grounding for factuality | §5 (selection preserves/raises quality); the real anti-hallucination lever (§4) |
| **[3a] Compute core** | 3 (SSM/RWKV + thin attention) | *How* to decode cheaply without unbounded growth | Flat-speed working memory that carries the "gist"; O(1)/token → never grows KV → never swaps | SPIKE F2 (flat), F3 (no swap) |
| **[2] Relevance/policy** | 2 (Quest/H2O/InfLLM) | *Which* KV pages to keep hot / load per step | The MMU / page-replacement: eviction + query-aware top-k selection over offloaded KV | SPIKE F5 (pure memoryless loses recall → needs a selective attention channel) |
| **[1] Tiered KV store** | 1 (PagedAttention/LMCache) | *Where* KV bytes live and how they move/reuse | Virtual memory: KV blocks RAM⇄NVMe, reuse across turns/sessions, budget guard | SPIKE F1 (cliff when KV spills), calc model |

**Soviet lineage mapping (from [research/02](research/02-soviet-lineage.md)):** [3a] = Stratonovich sufficient-statistic state; [2] = Pontryagin/Kantorovich optimal allocation; [1] = Kotelnikov/Kolmogorov "how little to retain"; [3b] = Pospelov situational/semantic memory.

---

## 2. The stack

```
┌─ Application (JVM, later) ───────────────────────────────────┐
│   @ContextStore / agent & RAG API                            │
└──────────────┬───────────────────────────────────────────────┘
     Panama FFM — COARSE boundary ("advance N tokens"), zero-copy off-heap
┌──────────────▼──── Core (native C/C++/Rust; MVP in Python) ──┐
│  [2] Relevance / Policy   hot-set · eviction · top-k pages   │
│  [3a] Compute core        hybrid SSM + thin attention        │
│  [1] Tiered KV store      PagedAttention blocks · RAM⇄NVMe · │
│                           reuse · BUDGET GUARD (never swap)   │
│  [3b] Semantic store      corpus → chunks → retrieval         │
└──────────────────────────────────────────────────────────────┘
```

The application "sees" a 500 GB context; the hot path holds only a bounded working set + an O(1) state + a retrievable disk. This delivers the original "10–100× more context than RAM" vision **honestly** — not by paging one giant KV to SSD (the naive idea the feasibility study disproved), but by keeping the corpus cheap on disk ([3b]), the gist in O(1) state ([3a]), and only the *relevant* KV pages hot ([2] over [1]).

---

## 3. Inter-layer contracts (interfaces)

Concrete types the MVP implements (Python now; the same shapes map to the native API later).

```
Chunk            = { id, text, tokens:int, source:str, position:int }

[3b] ContextStore
    ingest(docs: Iterable[str|Doc]) -> None        # chunk + index
    retrieve(query: str, k: int)    -> list[Chunk] # ranked by relevance

[1] MemoryBudget  (backed by calc/ram_crusher_model)
    __init__(ram_budget_bytes, ModelProfile, headroom_frac)
    per_token_kv_bytes()            -> float
    max_context_tokens()            -> int          # largest N s.t. weights+KV(N)+headroom <= budget
    fits(n_tokens)                  -> bool          # the never-swap guard

[2] WorkingWindow  (relevance = eviction policy, MVP form)
    pack(system, retrieved: list[Chunk], query, budget_tokens, count_tokens) -> PackResult
    #   fills the window with top-ranked chunks that fit; drops the rest;
    #   returns {prompt, used_tokens, kept:int, dropped:int}

Engine  (orchestrator)
    answer(query) -> {text, kept, dropped, used_tokens, within_budget}
    #   retrieve([3b]) -> budget-cap([1]) -> pack([2]) -> generate([3a] via injected model)
```

**Contract between layers, one request:**
1. `Engine.answer(q)` asks **[1] MemoryBudget** for `max_context_tokens()` given the model + RAM budget (the never-swap cap).
2. asks **[3b] ContextStore** for the top-k relevant chunks.
3. hands them to **[2] WorkingWindow.pack**, which keeps the highest-ranked chunks that fit under the budget and **drops the rest** (relevance-ranked eviction — the MVP stand-in for query-aware selection).
4. sends the packed prompt to the **[3a] compute core** (MVP: llama.cpp dense model; v2: hybrid) and returns the answer with budget/eviction telemetry.

---

## 4. Build order (by proven-ness)

- **MVP — DONE (in `ramcrusher/`, 49 tests):** **[3b]** ContextStore (BM25 + pluggable dense/hybrid retrieval, chunk overlap) + **[1]** MemoryBudget never-swap guard + **[2]-lite** packing + multi-turn Session. Demo: corpus ~113× the window answered on a 16 GB CPU box, no swap; RAG-through-engine NIAH = 100% (see [SPIKE.md](SPIKE.md) phase 3).
- **v1 — LARGELY BUILT:** ✅ **query-aware, budget-optimal selection policy** ([2] core: `KnapsackPolicy`, wired into `Engine` + `retrieve_scored`, now network-aware via `fetch_cost`/`net_budget`). ✅ **KV-page offload prototype** (`ramcrusher/kvpages.py`): paged KV + Quest-style per-page criticality → attend over only the top-k pages, which live on disk (composes with `tiered.ShardStore`+`prefetch_iter`). Measured: top-k recovers **full-attention quality (cos 1.000) touching 1/32 of tokens / reading 16× fewer bytes**; recent/random selection misses (cos ~0.3). This is the Quest+InfLLM+LMCache white-space, prototyped. ✅ **native kernel implemented** — `native/ramcrusher_kv.{h,c}` ports the top-k paged-attention to C, compiled with `zig cc`, **parity-tested against the Python reference** (`tests/test_native_kv.py`). ✅ **selection quality verified on a REAL model** — the kernel drives Qwen2.5-0.5B's decode attention ([sparse_attn.py](ramcrusher/sparse_attn.py), [docs](docs/real-model-sparse-kv.md)): Quest (top-k+sink+recent) reproduces the dense model's next-token decisions (100% top-1, KL≈0) selecting ~10–25% of KV pages, and a budget-matched StreamingLLM control fails where the needle is distant — isolating query-awareness. ⏳ **remaining (the real systems win):** wire this kernel into a **llama.cpp/ggml** attention graph (spec: [native-kv-offload.md](docs/superpowers/specs/native-kv-offload.md)) so it runs in-graph on a real decode and actually saves KV bytes/latency — the PyTorch prototype re-reads 100% of the cache, so it validates quality only.
- **v2 — research:** **[3a] hybrid SSM core** to fix the speed↔recall tradeoff we measured (dense 100%/slow ↔ RWKV fast/13%).
- **Unifying framing — "GC for the context"** ([gc_collector.py](ramcrusher/gc_collector.py), [docs](docs/gc-collector.md)): [1]+[2]+[3b] compose as a *generational, liveness-aware collector* — recent+sink hard-resident (young gen), high-liveness pages survive by being evicted last (soft), cold pages tier to NVMe and are recalled on demand (reversible), under the never-swap budget. Honest: LLM liveness is *estimated* (attention/retrieval), not proven reachability, so collection is reversible; measured value is head-dependent (helps retrieval heads, churns on local heads).
- **Delivery:** JVM `@ContextStore` SDK + orchestration over the native core via Panama FFM (coarse boundary); MVP is Python to validate the layer contracts fast, then port the hot path to native.

---

## 5. Non-goals / honesty
- MVP retrieval is lexical (BM25-lite) — pluggable; dense embeddings are a drop-in later. The MVP proves the *memory-OS plumbing*, not SOTA retrieval.
- MVP KV "tiering" is the budget guard + relevance packing, not yet physical NVMe block paging (that is v1).
- The compute core in the MVP is a stock llama.cpp dense model; the hybrid ([3a]) is v2.
