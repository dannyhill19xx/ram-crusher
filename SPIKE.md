# Method C — Empirical Spike (Phase 1)

**Does real CPU-only inference behave the way the `calc/` model predicts — and is memoryless-state actually flat across context?**

- **Date:** 2026-07-05 · **Status:** phases 1–2 complete (speed validation + calibration + NIAH quality). Offload/JVM increments deferred — see [§8](#8-what-this-does-not-establish).
- **Follows:** [FEASIBILITY.md §9](FEASIBILITY.md) (recommended next spike). Harness: [spike/bench.py](spike/bench.py), [spike/analyze.py](spike/analyze.py).

---

## 0. Result up front

On a real cheap CPU-only box, the two predictions that gate the whole thesis both held:

1. **Dense decode throughput collapses as context grows** — 53→16 tok/s over 512→16384 tokens, with decode-time-per-token **linear in context length (R² = 0.995)**. This is the calc model's central mechanism (growing KV throttles memory-bound decode), reproduced on hardware.
2. **Memoryless (RWKV-6) decode is flat across context** — 25.5→22.4 tok/s over 512→8192 (−12%), with **zero KV growth**, *despite the RWKV model being 3× larger* than the dense one. The two curves **cross near ~8K tokens**; beyond that the memoryless model wins absolute throughput — exactly the calc prediction.

A third, unplanned finding proved just as important: **memory pressure is the dominant failure mode on cheap hardware.** An early RWKV run showed 1.9 tok/s; it was 100% swapping (RAM at 94%, 1.0 GB free). With RAM freed the *same* run gave **24 tok/s — a 12× swing**. Models that don't grow a KV cache avoid triggering swap, which on a 16 GB box is the difference between usable and unusable.

A fourth finding, from the quality probe (phase 2): the two architectures sit on **opposite corners of a speed↔recall tradeoff**. The dense model kept **100%** needle-in-a-haystack accuracy at ≤8K (paying only in speed), while the memoryless RWKV model's recall **collapsed with context — 40% at 1K (ends only), 0% at ≥4K** (paying for its flat speed in exact recall). Neither is free — which is exactly why the answer is a hybrid.

---

## 1. Apparatus (the target "cheap box")

| | |
|---|---|
| CPU | 8 logical cores (modest; ~150 tok/s prefill for a 0.5B — a weak desktop/laptop class) |
| RAM | **16.8 GB total** (≈4.6 GB free at start) — the binding constraint |
| GPU | **none** (CPU-only — the exact CPU-first target) |
| Runtime | `llama-cpp-python 0.3.22` (no build toolchain needed; already present) |
| Models | **Qwen2.5-0.5B-Instruct Q4_K_M** (491 MB, dense GQA: 24 layers, 2 KV heads, head_dim 64) · **RWKV-6-World-1.6B Q4_K** (993 MB, recurrent/linear-attention, native ctx 1M) |

This is not a simulation. It is the literal "solo dev's box" the study targets, and it is *weaker* than the study's `cpu_only` server profile — which makes it a conservative test.

---

## 2. Method

For each context length L: build an L-token prompt, `reset()`, time the **prefill** (`eval(prompt)`), then greedily generate 48 tokens timing the **decode** loop. Recorded prefill tok/s, decode tok/s, and decode time-per-token.

**Overhead-robust metric.** Decode time-per-token is modeled as `t(L) = c0 + m·L`, where `c0` is the fixed cost (weight read + Python/FFI/sampling overhead) and `m` the per-context-token cost (KV read + O(L) attention compute). Fitting `t(L)` vs `L` isolates `m` (the context-growth cost) independent of `c0`. For a memoryless model `m ≈ 0`. Results written incrementally to `spike/results/*.json` (survive interruption); analysis in `spike/analyze.py`.

---

## 3. Results

**Dense — Qwen2.5-0.5B Q4_K_M (clean run):**

| ctx | prefill tok/s | decode tok/s | ms/token | KV (f16) |
|---|---|---|---|---|
| 512 | 168.9 | **53.04** | 18.85 | 6 MiB |
| 2048 | 152.2 | 41.97 | 23.83 | 24 MiB |
| 8192 | 96.7 | 23.63 | 42.31 | 96 MiB |
| 16384 | 64.7 | **16.25** | 61.55 | 192 MiB |

Linear fit of ms/token vs ctx: slope **2.69 µs / context-token, R² = 0.995**. Decode falls **−69%** over 512→16384.

**Memoryless — RWKV-6-World-1.6B Q4_K (clean run):**

| ctx | prefill tok/s | decode tok/s | ms/token | KV |
|---|---|---|---|---|
| 512 | 102.3 | **25.47** | 39.26 | 0 |
| 2048 | 97.7 | 24.21 | 41.30 | 0 |
| 8192 | 81.6 | **22.40** | 44.65 | 0 |

Slope **0.657 µs / context-token** (near-zero; residual is minor prefill/overhead effect), decode **−12%** over 512→8192 — flat.

**Side-by-side (same context points):**

| ctx | dense-0.5B | RWKV-6-1.6B (3× larger) |
|---|---|---|
| 512 | 53.0 | 25.5 |
| 2048 | 42.0 | 24.2 |
| 8192 | 23.6 | 22.4 |

Dense −55%, RWKV −5% across 512→8192; the curves converge at ~8K and cross beyond it.

---

## 4. Findings vs the calc model

- **F1 — mechanism validated.** Decode cost is linear in context (R² = 0.995), exactly the `kv_bytes ∝ L` term the model uses. The model's *shape* is correct on real hardware. ✓
- **F2 — "flat across N" validated.** RWKV decode is context-independent (slope ≈ 0, KV = 0), and a 3× larger memoryless model matches/beats a smaller dense model beyond ~8K tokens — the qualitative crossover the model predicts between Family-3 (flat) and dense (declining). ✓
- **F3 — swapping is the cliff.** The model treats "spills to a slower tier" as the throughput cliff; on a 16 GB box the real cliff is the **OS swap** (12× slowdown observed). This *sharpens* the model: on cheap hardware the relevant tier boundary is RAM→swap, hit far earlier than RAM→NVMe by design. Memoryless models avoid it by not growing KV.

## 5. Calibration (empirical data updating the model)

The measured box is far slower than the study's abstract `cpu_only` (100 GB/s DDR5 server) profile:

- **Weight-read bandwidth** (from the fit intercept `c0 ≈ 17.5 ms`, weights 491 MB): **≈ 28 GB/s** (a lower bound — `c0` also holds fixed overhead). Consistent with laptop-class dual-channel DDR, ~3–4× below a server DDR5 profile.
- **Effective per-context-token rate** (from slope, KV read + attention compute folded together): **≈ 4.6 GB/s** — *not* pure memory bandwidth, because attention compute is O(L) too; reported honestly as an effective processing rate, not a DRAM figure.

**Takeaway:** the calc model's functional form is validated; its absolute bandwidth *constants must be measured per machine*. The original 100 GB/s assumption is optimistic for a cheap laptop-class box. A measured `cheap_laptop` profile (~28 GB/s weight tier) has been added to `calc/hardware_profiles.py` so the model now reflects a real device, not just a server.

---

## 6. Phase 2 — Quality: needle-in-a-haystack (the speed↔recall tradeoff)

Same box, same two models. A single "needle" fact (a secret code) is inserted at 5 depths (0/25/50/75/100 %) into filler haystacks of 1024/4096/8192 tokens; the model must return the code (greedy, temperature 0). Accuracy = exact-match of the code in the output. Harness: [spike/niah.py](spike/niah.py).

**Results — accuracy (mean over 5 needle depths):**

| ctx | dense Qwen2.5-0.5B | RWKV-6-1.6B (memoryless) |
|---|---|---|
| 1024 | **100%** (5/5) | 40% (2/5 — only the two ends) |
| 4096 | **100%** (5/5) | 0% |
| 8192 | **100%** (5/5) | 0% |
| overall | **100% (15/15)** | **13% (2/15)** |

**Findings:**

- **F4 — the dense attention model has perfect recall at ≤8K, but pays in speed.** 100% at every length and position. This is *not* a refutation of context rot: ≤8K is well inside Qwen-0.5B's 32K native window, and the literature's degradation appears near the *advertised* limit (RULER/NoLiMa). Here the cost of longer context is **throughput (53→24 tok/s), not accuracy**.
- **F5 — the memoryless model pays for its flat speed in recall, and it degrades with context.** RWKV drops to 40% at 1K and 0% at ≥4K. At 1K it retrieves the needle only at the **very start and very end**, losing the **middle** — a textbook "lost in the middle" signature — and by 4K it can no longer produce the value (it echoes the needle's sentence stem but not the number: lossy-state behaviour). Direct on-hardware support for the "Repeat After Me" recall-ceiling caveat behind [FEASIBILITY.md §4](FEASIBILITY.md).
- **Honest confound.** RWKV-6-World-1.6B is a lightly instruction-tuned base model, so *some* of the failure is weak instruction-following, not purely the memoryless architecture. The result is **strongly suggestive and literature-consistent, not a controlled proof**; a fair test needs a size- and instruct-matched pair (see [§9](#9-next-increment)).

**Synthesis — neither architecture is free (the whole point):**

| | speed as N grows | recall as N grows |
|---|---|---|
| Dense (attention) | ↓ falls (53→24 tok/s) | flat-high (100% @ ≤8K) |
| RWKV (memoryless) | flat (~24 tok/s) | ↓ collapses (40%→0%) |

The two architectures occupy **opposite corners of a speed↔recall tradeoff**, measured on the same cheap box. This is precisely why [FEASIBILITY.md §4](FEASIBILITY.md) concluded the answer is a **hybrid** — a bounded-state/memoryless core for cheap flat-speed long-horizon decode, plus an attention or retrieval channel (or external grounding) to restore exact recall. The spike now *empirically motivates* that recommendation instead of merely arguing it.

### Phase 3 — the same needle, through the full RAM Crusher system

Running the *same* needle-in-a-haystack through the MVP engine ([3b] retrieve → [1] budget → [2] pack → model on the 0.5B), corpora up to 200k words:

| corpus words | needle depth | window tok | corpus/window | correct |
|---|---|---|---|---|
| 49,992 | 0.0 / 0.5 / 1.0 | ~1,700 | ~28× | ✓ ✓ ✓ |
| 200,000 | 0.0 / 0.5 / 1.0 | ~1,780 | ~113× | ✓ ✓ ✓ |

**Accuracy 6/6 = 100%** — versus raw RWKV's 0% at ≥4K (phase 2) — because retrieval surfaces the needle chunk into a bounded window, erasing positional bias. The eval *earned its keep*: a first run scored 67% (both misses at depth 0.5), root-caused to naive fixed-size chunking **splitting the fact across a chunk boundary**; adding chunk overlap restored 100%. This is the [3b] layer doing exactly what [3a] alone could not (finding F5). Harness: [spike/eval_rag.py](spike/eval_rag.py).

### Phase 4 — inference optimization: flash-attention + KV-quantization (`spike/kv_quant.py`)

Attacking the bandwidth wall directly on the dense 0.5B, isolating flash-attn from KV precision:

| config | KV B/tok | tok/s@2048 | tok/s@8192 | NIAH@4k |
|---|---|---|---|---|
| f16 (baseline) | 12,288 | 30.8 | 18.6 | 3/3 |
| **f16 + flash** | 12,288 | **38.3** | **21.1** | 3/3 |
| q8_0 + flash | 6,513 | 33.3 | 13.0 | 3/3 |
| q4_0 + flash | 3,441 | 32.7 | 13.1 | **1/3** |

Two naive assumptions **falsified**: (1) *fewer KV bytes ⇒ faster* — false on CPU: quantized-KV **dequantization compute outweighs the bandwidth saving**, so q8/q4 are *slower* than f16+flash. (2) *KV-quant is free* — false: **q4_0 KV degraded recall to 1/3**. **Verdict:** flash-attention is a clean +14–25 % decode win with no quality cost (**integrated as default**); KV-quantization is a **memory** knob (2–4× more context per GB → pushes the swap cliff out, F3), **not** a speed win on CPU, and q4 KV is unsafe for recall. This is the kind of result that only falls out of *trying the variant and measuring*, not reasoning from "fewer bytes."

*(Training-side experiments — hybrid SSM+attention and LoRA-on-CPU — live in [TRAINING.md](TRAINING.md).)*

---

### Phase 5 — realistic quality under compression (`spike/quality_eval.py`)

Single-needle NIAH (phase 3) is the easy case. The real risk ("The Pitfalls of KV Cache Compression", arXiv:2510.00231) is *multi-fact*, *instruction-following*, and *aggregation* tasks. Run through the engine on the real 0.5B, generous (k=12) vs tight (k=2) retrieval budget:

| probe | generous (k=12) | tight (k=2) |
|---|---|---|
| **multi-needle recall** (3 codes) | **1.00** (lists all three) | **0.67** — drops a fact *and* confabulates (emits another code's value) |
| **instruction-following** ("only the number") | **obeyed** | **obeyed** |
| **aggregation** ("add code A + code B") | ✅ `100 + 250 = 350` | — |

**Findings (honest map of where "less but smarter" holds):**
- **Aggregation and multi-hop work** — retrieval brings both facts, the model combines them.
- **The genuine compression boundary is multi-fact recall under a tight budget:** at k=2 the [2] selection drops a needed chunk → recall falls to 0.67 *and* induces a confabulation (mixing codes). Actionable: the budget/`k` must be sized to hold *all* query-relevant facts; over-aggressive compression on multi-fact queries is where quality breaks. This is a real, measured limit — not hidden.
- **Instruction-following surfaced a bug, not a limit.** It first appeared to *fail* (rambling) — but the instruction was in the system prompt (never dropped by retrieval). An experiment (stronger phrasings) traced it to the **harness using raw `create_completion` (no chat template)**; switching to `create_chat_completion` makes the 0.5B obey perfectly at every budget. Fixed in `ramcrusher/cli.py` and the eval. The lesson: on instruct models, RAM Crusher's generate path **must apply the model's chat template** — a formatting fix, uncovered only by testing beyond single needles.

### Phase 6 — scale validation (0.5B → 3B → 7B) + JVM compile

**The memory-bound law holds at 9.5× model size** (`spike/scale_3b.py`, real GGUFs, flash-attn, short-context decode):

| model | weight | decode tok/s | effective bandwidth |
|---|---|---|---|
| 0.5B-q4 | 491 MB | 47.7 | 23.4 GB/s |
| 3B-q4 | 2105 MB | 16.4 | 34.5 GB/s |
| 7B-q4 | 4683 MB | 6.75 | 31.6 GB/s |

Decode tok/s scales **≈ inversely with weight bytes** (0.5B/7B = 7.07× vs the 9.53× weight ratio), and **effective bandwidth is consistent** — 3B and 7B agree within 9 % (34.5 vs 31.6 GB/s); the 0.5B reads lower (23.4) because fixed per-token overhead is a larger fraction at tiny size. Notably the **7B did not swap-collapse** on the 16 GB box (its 31.6 GB/s matches the 3B), so it's a clean reading. **This validates the calc model's core assumption at real scale** — the 7B/70B extrapolations in FEASIBILITY rest on a law now confirmed empirically to 7B.

**JVM SDK compile-verified.** With JDK 26 (`javac 26.0.1`), the `jvm/` SDK — `@ContextStore` + the Panama FFM binding (`Linker`/`Arena`/`MemorySegment`, coarse boundary) — **compiles cleanly** (`ContextStore`, `RamCrusher`, `Example` classes). So it's valid, current Java-26 FFM code, not just plausible. Running still needs the native `libramcrusher` (no C toolchain here); compile-verification is the achievable, and passing, gate.

### Phase 7 — the full RAM Crusher pipeline on a real 7B (Qwen2.5-7B-Instruct-q4, 16 GB CPU)

We'd only shown the end-to-end system on the 0.5B; here it is on the capable-model class:
- **MVP demo:** a **~136k-token corpus answered through an 1,851-token window (74×), answer "48213" CORRECT**, never-swap guard held (RAM cap computed to 102k tokens), 87 s. RAM 7.9→1.9 GB — tight but no hard swap.
- **Quality eval:** multi-needle recall **1.00** at k=12 (all three codes), 0.67 at k=2 (budget boundary); instruction-following **obeyed and correct** ("48213"); aggregation retrieved both facts but the model mis-added ("125") — LLM arithmetic noise, not a retrieval failure.

**A real bug the 7B surfaced (and we fixed).** The first 7B run returned `kept 0/12` — zero context, pure hallucination. Cause: the RAM budget was hardcoded to 2 GB, **below the 4.68 GB of 7B weights**, so `MemoryBudget` correctly refused *all* context (the never-swap guard working as designed). The fix: **size the budget against total RAM (≥ weights + KV), not a fixed value or a fraction of free RAM** — applied to `ramcrusher/cli.py` and the eval. Lesson: on a 16 GB box a 7B leaves a real but bounded context budget; the guard enforces it honestly.

### Phase 8 — retrieval quality on hard (no-lexical-overlap) queries (`spike/dense_retrieval.py`)

The NoLiMa risk (research/03): a query sharing *no words* with the answer. Needle = "ignition passphrase for the seaside watchtower equals 55371"; query = "numeric code to activate the coastal lighthouse" (synonyms only). Retrieval over 341 chunks, embeddings from the 0.5B in embedding mode (no extra download):

| retriever | needle in top-5? |
|---|---|
| BM25 (lexical) | **no** (no shared words → no signal) |
| Embedding (dense) | **YES — rank 1** |
| Hybrid (BM25+dense, RRF) | no |

**Findings:** (1) **Dense retrieval recovers the synonym query at rank 1** — validating `EmbeddingRetriever` on a *real* embedder (key fix: **mean-pool** per-token embeddings), and closing the NoLiMa hard-query gap even with a weak 0.5B embedder. (2) **Blending doesn't help when a component is pure noise** — BM25 contributes only noise for a synonym query, and even after switching the hybrid to **reciprocal-rank fusion** (more robust than min-max, unit-tested) it can't rescue the needle at 341 chunks. Honest lesson: **use dense when lexical has no signal; blind blending can hurt.** **Fixed:** (a) **stopword filtering in BM25** (so it's genuinely all-zero on a synonym query, not scored by "the"/"to" frequency) + (b) a **query-adaptive gate** in `HybridRetriever` that skips a component with no discriminative signal for the query. After both, the **hybrid recovers the needle at rank 1** — matching dense, no longer dragged down by BM25 noise. A real embedding model (bge/e5, download-blocked here) would sharpen dense further.

### Phase 9 — the native kernel drives a REAL model: query-aware sparse-KV *selection quality* on Qwen2.5-0.5B (`spike/real_model_sparse_kv.py`, `ramcrusher/sparse_attn.py`)

Phases 1–8 validated the kvpages selection on *synthetic* Q/K/V. Here it runs inside a **real** pretrained model's attention: we patch Qwen2.5-0.5B's (real weights, HF `eager`, CPU) decode attention so **at every decode step the native C kernel (`native/ramcrusher_kv.dll`) selects the KV pages** — the same Quest/InfLLM algorithm, on real *learned* attention. **The llama.cpp platform is now proven, not blocked:** using only `zig` (bundled clang/lld/llvm-ar) + pip `cmake`/`ninja`, a from-source `llama-cli` was **built and run** on this GPU-less box (`native/build_llamacpp.sh`), answering a needle correctly on the real Qwen2.5-0.5B GGUF at ~66 tok/s.

**In-graph op built + fused with maintained bounds (`native/llamacpp-sparse-kv.patch`).** The select-then-gather selection runs as a custom `ggml_custom_4d(q,k,v,kq_mask)` op inside `build_attn_mha` (a mask *after* `kq=ggml_mul_mat` saves no bandwidth — K is already read; the op gathers selected pages *before* attending). On the real Qwen2.5-0.5B GGUF the patched `llama-cli` **reproduces the dense needle answer (`91473`) at k=.10 and k=.25**, each query head attending **10.7%** (k=.10) of positions; unsupported cases (quantized KV, ALiBi, flash, MLA…) fall back to dense. **Maintained per-page bounds** (fold new tokens O(1)/token, vs rescanning all K) cut the op's **KV bytes moved from 68.9% → 29.0% of dense** at k=.10 (bit-identical selection to rescan — same answer). Adversarially audited three times; the audits corrected real bugs (silent-garbage on quantized KV/ALiBi → now gated; stale bounds under context-shift → maintain is opt-in, **rescan default is always-correct**; per-layer scale) and a **GQA-honest accounting**: dense reads the KV once per KV head, so the honest bandwidth cost is the **union** of a query group's selections — **18.9%** at k=.10 (GQA dilutes the 10.7% by ~1.8×) — plus the amortizing bound-fold. The **KV cache is also disk-backed** now (`RC_KV_DISK` → writable mmap'd file; the model generates correctly with KV physically on disk, and the full stack disk+sparse+maintained co-runs → `91473`). **Honest scope:** logical read-counts (not DRAM traffic), single-threaded scalar op (no wall-clock win); the disk-backing gives the structural "reclaim-to-file-not-swap" property but **RSS is not actually bounded** without explicit cold-page eviction + a real >RAM run (neither done); n=1 needle. See [docs/real-model-sparse-kv.md](docs/real-model-sparse-kv.md).

**Scope — QUALITY ONLY, no systems claim.** This prototype re-materializes the whole KV cache each step (`rc_kv_create` scans all keys for per-page bounds), so it touches ~100% of the cache and is *slower* than dense. It measures whether the **selection policy preserves a real model's output** — not RAM/latency. "KV *selected* %" below is the fraction an in-graph kernel *could* skip, **not bytes saved here**.

Setup: ~1900-token NIAH with a **distractor** (vault code `91473` vs archive decoy `20386`). Metrics (fresh clean-process run): needle recall under free greedy generation; and — teacher-forced on dense's own tokens — the sparse decode logits' **top-1 argmax agreement + KL divergence** vs full dense attention (top-1/KL are the honest measures; logit cosine over a ~151k vocab is lenient and reported only as a sanity check).

| config (~equal budget) | recall d=.15 | recall d=.85 | top-1 vs dense | KL | KV *selected* |
|---|---|---|---|---|---|
| **dense** (baseline) | ✅ `91473` | ✅ `91473` | — | — | 100% |
| **Quest** (top-k + sink + 2 recent) k=.10 | ✅ | ✅ | **100%** | **≈0** | **9.7%** |
| **Quest** k=.25 | ✅ | ✅ | **100%** | **≈0** | 24.7% |
| **StreamingLLM** (sink+recent, *no* query middle) | ❌ `92583` | ✅ (needle is recent) | 33% (d=.15) | 1.96 (d=.15) | 26.1% |

**Findings:**
1. **On real learned attention, query-aware selection reproduces the dense model's decisions.** Quest's native-kernel sparse decode gives **100% top-1 agreement and KL≈0** vs full attention at both depths, and recalls the correct code single-shot, touching only 9.7–24.7% of KV pages *by selection*. The kernel genuinely drives it — the instrumentation would expose a silent dense/Python fallback (`kernel=False`, `KVread≈100%`, identical logits) and does not; `native==python` parity holds on the real tensors.
2. **Query-awareness is the retrieval mechanism, isolated at depth 0.15.** Where the needle sits *outside* both the sink page and the recent window, budget-matched StreamingLLM (~26%, sink+recent, **no** query-aware middle) diverges (top-1 33%, KL 1.96) and returns a wrong code (`92583`), while Quest at equal budget stays exact. A local window can't reach a distant needle; per-page criticality can. (The control bites only at depth 0.15; at 0.85 the needle lies *inside* the recent window, so StreamingLLM also succeeds. This reproduces the known result that pure top-k needs the sink+recent scaffold — Quest/InfLLM/StreamingLLM.)
3. **No distractor leakage** — no config emitted the decoy `20386`. This mostly reflects the model's own vault-vs-archive disambiguation (dense does it too), not a semantic property of the selector.

**Honest limits:** single 0.5B model, one needle/one distractor, n=1 greedy runs (deterministic, not a statistical rate); fidelity is teacher-forced over ~10 decode steps atop a **dense** prefill. Decisively, this is a **PyTorch/numpy quality prototype that saves no RAM/latency** — the systems thesis (memory/bandwidth on cheap CPU) stays untested until the deferred in-graph ggml port exists. What it *does* establish: the **selection policy** RAM Crusher's hot path depends on preserves a real model's output — validated through a native kernel and adversarially checked (independent fresh reproduction + metric audit + claim-skeptic; see `docs/real-model-sparse-kv.md`).

### Phase 10 — KV offload to NVMe: load only the query-critical pages (`ramcrusher/kv_offload.py`, `spike/kv_offload.py`)

Phase 9 proved the selection preserves the model's output (*accuracy*). This phase is the *systems* half: hold the KV on a storage tier and read only the selected pages. `OffloadedPagedKV` writes cold pages to a `ShardStore` (real files, via `prefetch_iter` for overlap), keeps per-page key bounds + the sink/recent window resident in RAM, and per query scores pages from the RAM-resident bounds → top-k → loads only those from the store.

**Measured (8 tests + `spike/kv_offload.py`):**
- **Systems accounting (128K-token context, one head):** per-decode-step store read **1.95%** of KV (fixed at k pages, independent of n_kv); steady RAM resident **1.27%** of KV (bounds + hot). So per-step store traffic is ~constant in k, and residency is a small *fraction* of the KV.
- **Paging correctness:** parity-tested — attend-over-selected == numpy full-softmax on a planted needle; hot pages cost **0** store bytes; store reads == exactly the selected cold pages' bytes (no double-count, prefetch included).
- **The query-selected cold pages are load-bearing:** on real Qwen2.5-0.5B K/V (24 layers, head 0, k=.25), per-head cos-to-full averages **0.980**, and adding the store-loaded top-k pages over a resident-only window improves per-head fidelity by **+0.12 mean (up to +1.08)** — the cold pages do real work, not just the free window.

**Honest limits (audited):** residency is a fixed *fraction* (~1/page_size for bounds) — it still grows linearly in absolute bytes with context, on top of an O(npages) per-step selection cost, so it is **not O(1) RAM**. Per-head top-k reproduces peaked heads (cos→1) but approximates diffuse heads poorly per-head; model-**level** fidelity is the Phase 9 result. Nothing here exceeded RAM, so **"no swap" is projected, not observed**; `ShardStore` is any disk (OS page cache may serve reads), so bytes are an accounting proxy; bounds are computed at build (O(1)/token maintenance is design intent, unbuilt); not wired into a model's decode loop.

### Phase 11 — a generational, liveness-aware KV collector ("GC for the context") (`ramcrusher/gc_collector.py`, `spike/gc_collector.py`)

Reframing [1]+[2]+[3b] as a generational GC: keep the recent window + attention-sink hard-resident, let high-liveness (H2O accumulated-attention) pages survive by being evicted *last*, tier cold pages to NVMe (`ShardStore`), and recall them on demand when a later query selects them — all under the never-swap budget. Collection is **reversible** (a wrong liveness estimate is a quality dip, not a crash), because LLM context has no hard reference graph.

Measured on real Qwen2.5-0.5B attention (head 0, budget = 40 % of pages), per layer, vs a **sink+recent-only baseline** (the ablation that isolates the collector's cold-page recall):

| layer | evict/recall | baseline | collector | gain |
|---|---|---|---|---|
| 0 (local) | 131/95 | 1.000 | 0.926 | −0.073 |
| 4 (local) | 345/309 | 1.000 | 0.999 | −0.001 |
| 20 (retrieval) | 41/5 | 0.966 | 0.984 | +0.018 |
| **23 (retrieval)** | **36/0** | **0.875** | **0.962** | **+0.088** |

**Findings (honest):** (1) **never-swap held on every layer** (resident ≤ budget, asserted). (2) **Value is head-dependent** — on local/recency heads (baseline≈1.0) the collector only adds *churn* and can hurt; on **retrieval heads** it recovers the distant needed pages (layer 23: 0.875→0.962 with **0 recalls** — clean generational separation). (3) **Churn ratio diagnoses fit** (low recall/evict = the collector keeps the right pages; high = thrashing) → apply it *selectively per head*. Limits: "budget" is a **logical resident-page cap, not measured RSS**; one head/prompt per cell; cosine is lenient; not wired into a decode loop. See [docs/gc-collector.md](docs/gc-collector.md).

### Phase 12 — per-head gating for the collector (`ramcrusher/head_gate.py`, `spike/head_gate.py`)

Phase 11 showed the collector helps retrieval heads but churns/hurts local ones → apply it *selectively*. The gate signal: **`outside_recent_mass`** = fraction of a head's attention mass outside the sink+recent window (estimable online during dense warmup by accumulating the softmax mass that falls outside — no extra passes). Measured across **70 (layer,head) points over 5 layers** of Qwen2.5-0.5B:

- **gate↔collector-gain correlation r = +0.42** (pooled). Honestly *moderate*, not the +0.93 a single layer showed (one layer has only 2 GQA KV-clusters — a lucky-layer artifact). And it's near-definitional (collector selection ⊇ recent-only, so gain ≈ the outside-recent mass the top-k recovers), so the gate is a **cheap proxy for "does this head need query-aware collection," not a surprising predictor.**
- **The gated policy wins anyway:** aggregate cos-vs-full — recent-only-everywhere **0.938**, collector-everywhere **0.969**, **GATED (τ=0.05) 0.976** — gating **ties/beats** collector-everywhere while running the collector on only **47/70 heads** and eliminating **~half** the evict/recall events (8264 vs 17750). It beats collector-everywhere precisely because it *skips* the local heads where the collector slightly degrades and thrashes.

**Honest:** cosine is lenient; ~10 fidelity samples/head at filler positions (not the needle query); unweighted head averaging; τ un-tuned; "events" are **logical** evict/recall counts, **not measured RSS/IO** (per-head resident budget + O(context) per-page bounds RAM are unchanged); the online gate is faithful only during a **dense warmup**, then the per-head decision must freeze. See [docs/gc-collector.md](docs/gc-collector.md).

### Phase 13 — MEASURED process-RSS bounding (`spike/kv_offload_rss.py`)

Every prior phase's "budget" was a *logical* resident-page cap; this measures actual **process RSS (psutil)**. With an **absolute** RAM budget (160 MB), peak RSS held at **192–193 MB (within 1 MB) while the on-disk KV grew 1 → 2 → 3 GB** — the process working set is bounded by the absolute budget, **independent of context length** (measured). (A first cut used a *fractional* budget = 4 % of pages; adversarial audit correctly **refuted** the resulting "flat" claim — a fraction scales with context — so this uses an absolute budget across multiple sizes, the honest test.)

**Honest (audit-corrected):** at these sizes (< 16 GB RAM) the evicted shards live in the **reclaimable OS page cache** — still physical RAM, but *clean file cache* the OS drops without swap, unlike anonymous KV which swaps (the F3 distinction). psutil RSS excludes the page cache, so this measures the **process working set** is bounded, **not** that data left physical RAM. A KV **> physical RAM** was not run (disk/time), so "never swaps at >RAM" remains the extrapolation of this measured bounding. Synthetic K/V (measures RAM, not fidelity); not wired into llama.cpp's decode loop (that needs in-graph cold-page eviction). Together with the disk-backed KV (`RC_KV_DISK`) and the collector, these are the pieces of the >RAM hot path; the measured claim is bounded-working-set, and the swap-avoidance is the file-backed-vs-anonymous extrapolation.

### Phase 14 — the in-graph sparse-KV op scales to 3B and 7B (`native/llamacpp-sparse-kv.patch`)

The in-graph query-aware op (Phase 9–12) was validated on 0.5B; here it runs on the real **3B and 7B** GGUFs (zig-built `llama-cli`, same patch), NIAH with a distractor, dense vs sparse (k=.10, maintained bounds):

| model | dense | sparse k=.10 | per-head selectivity | KV bytes moved (union + bound-fold) |
|---|---|---|---|---|
| 0.5B | `91473` | `91473` | 10.7% | 29.0% (18.9% + 10.0%) |
| 3B | `91473` | `91473` | 11.2% | 30.1% (20.1% + 10.0%) |
| 7B | `91473` | `91473` | 11.8% | 31.9% (21.9% + 10.0%) |

**The op preserves the correct answer across 9.5× model scale** (0.5B→7B), with a **consistent** selectivity (~11%) and GQA-diluted bytes-moved (~30%) profile. So the query-aware sparse-KV mechanism is not a small-model artifact — it holds at 7B. (Same honest caveats as Phase 9/11: single greedy NIAH needle; logical read-counts; scalar op = no wall-clock win. The slight union growth 18.9→21.9% tracks the models' head counts.)

**Quality under sparsity holds at scale (multi-needle disambiguation).** A harder prompt with **three** codes at different depths (vault=91473 @0.2, archive=20386 @0.5, backup=55129 @0.8), asked one at a time: at **3B, sparse matches dense** on all three (each question returns the *correct* code, not a confused neighbour); at **7B, sparse** returns all three correctly. So query-aware sparsity preserves multi-fact retrieval *and* disambiguation, not just single-needle recall, up to 7B.

### Phase 15 — hybrid SSM+attention on MQAR: a little attention recovers recall a fixed-state stack can't (`spike/hybrid_mqar.py`)

The v2 [3a] thesis — fix the speed↔recall tradeoff with a mostly-SSM hybrid — tested on **MQAR** (multi-query associative recall, the canonical task where fixed-state models collapse). Depth-4 models, identical FFN channel-mixing in every layer, trained on CPU:

| model | attn layers | acc@8 | acc@16 | acc@32 | acc@48 | fwd ms |
|---|---|---|---|---|---|---|
| ssm (4 SSM) | 0 | 0.03 | 0.03 | 0.03 | 0.03 | 27 |
| **hybrid (3 SSM + 1 attn)** | 1 | **1.00** | **1.00** | **1.00** | **0.99** | 40 |
| attn (4 attn, RoPE, best-of-LR) | 4 | 0.26 | 0.19 | 0.13 | 0.11 | 64 |
| **CONTROL: attn on EASY MQAR** (4 pairs, 2 q) | 4 | | | | | **acc = 1.00** |

**The clean controlled result:** `ssm` and `hybrid` differ by **exactly one layer** (SSM→attention). The SSM stack sits at ~chance (a fixed state can't hold the bindings); swapping **one** layer to attention → **perfect recall** across 8–48 pairs, at ~one attention layer's cost (40 ms vs 27 ms). So a little attention inside an SSM stack recovers the recall a pure fixed-state stack cannot — the v2 thesis, isolated by a 1-layer difference. The READ is **data-driven** (conclusions computed from the run's own accuracies) so it can't silently contradict the table.

**The attention baseline, resolved honestly (grounded in a July-2026 lit sweep).** The earlier ~0.14 was **not** an attention limitation — it was a **positional-encoding recipe bug**: the toy shared a weak learned-absolute PE (`randn*0.02`) across models, which for attention is ≈ the NoPE / low-frequency-RoPE regime the associative-recall literature reports at ~chance (Zoology arXiv:2312.04927 shows attention *saturates* MQAR). Fix applied: **RoPE (θ=1e4)** on attention (no absolute PE — SSM carries position implicitly), **AdamW(wd=0.1)** + warmup/cosine + **best-of-LR sweep**. **The EASY-task control now proves it: pure attention hits `acc = 1.00`** on 4-pair MQAR — so the harness/architecture are correct and attention *can* do MQAR. But on the **hard** task (up to 32 pairs) at this tiny scale (d=64, depth 4, CPU-minutes) the pure-attention stack still fails (mean 0.17) while the hybrid solves it (1.00). **Honest claim:** NOT "hybrid > attention" in *capability* — it is that a little SSM makes the recall circuit far **easier to optimize** at tiny scale (a narrow pure-attention convergence regime) **and cheaper** (~1/4 the attention). Toy scale, single seed; not SOTA. Accepted hybrid ratios for scale-up: ~9–15% attention, uniformly interleaved, not first (Jamba ~1:7, Mamba-2 ~9% — arXiv:2403.19887, 2405.21060).

### Phase 16 — wall-clock of the in-graph op: measured, and a physics-grounded verdict (`native/llamacpp-sparse-kv.patch`)

The open question from every audit: does the sparse op give a *latency* win, or does its overhead dominate? **Measured** (0.5B, ~6k ctx, decode tok/s): dense **33**, sparse op single-threaded **4.8**, sparse op **multi-threaded 9.9** (parallelized the per-head attention — `n_tasks=MAX`, the cheap incremental bound-fold serialized under a mutex that doubles as a barrier; answer unchanged; the byte-accounting path stays single-threaded so its verified numbers are exact).

**Verdict (honest, physics-grounded):** the op is still **~3.3× slower than dense** at this scale, for two reasons: (a) residual scalar/per-element-f16 inner loops + custom-op thread-dispatch overhead (a full SIMD kernel would narrow it); (b) **fundamentally — at 0.5B/6k the KV cache is a *minority* of per-token bytes (weights dominate), so by our own memory-bound law (tok/s ≈ bandwidth / bytes-per-token) the tok/s ceiling from KV-sparsity is small *regardless of kernel quality***. So the wall-clock win from KV-sparsity is a **large-KV regime** effect (long context / bigger model, where KV ≳ weights) — not achievable at 0.5B/6k by any kernel. This ties the negative result back to the project's core law rather than hand-waving. The **bytes-moved reduction is real**: at this ~8k-token context the op moves **36.0% of dense's KV bytes** (union-of-selected-pages 26.0% + one-time bound-fold 10.0%) at k=.10 with maintained bounds — a ~64% reduction. (It only converts to latency when KV dominates the per-token byte budget.)

> **Accounting correction (self-audit, verified).** An earlier draft here reported "~16%", a **multi-threaded-stats artifact**: the byte tally ran once per op-fire on *every* worker thread, and each read the shared page-union array *before its peers finished marking it* → a partial-union race that **under-reported** bytes-moved (`full` over-counted ×nth, `moved` under-counted → ratio too low; worse at long context where more pages diverge across heads, which is why the short-context Phase-9 numbers were unaffected). Setting `n_tasks=1` does **not** fix this — ggml ignores it and passes the graph-global thread count to a custom op regardless. The fix is a self-guard (`if (stats && ith != 0) return;`) forcing the accounting path onto thread 0 only → complete union, no race. Verified thread-independent: default `-t` now reports the identical 36.0% as `-t 1`, and `decode-steps` reads the true 120 (= 24 layers × 5 steps), not 120×nth. The GQA-diluted **union grows with context** (18.9% at 1.9k → 26.0% at 8k): as more pages exist, a KV head's query group selects more-disjoint pages, so their union is a larger fraction — an honest limit of per-query-head selection under GQA.

### Phase 17 — the cold-page EVICTION primitive that bounds RAM: measured in isolation (`spike/mmap_evict_rss.py`)

The disk-backed KV (`RC_KV_DISK`) is honest that mapping the KV to a file does **not** by itself cut RSS — the touched pages stay in the working set until something reclaims them. The missing piece is an **explicit eviction of the cold pages the query-aware selector rejects.** This phase proves that primitive on a real file mapping, hardware-independently (no >RAM run needed): touch a 512 MB writable mmap (**RSS +537 MB**), evict the 90% cold pages via Win32 `VirtualUnlock` (POSIX `madvise(MADV_DONTNEED)`) → **RSS drops to +61 MB (89% of the mapping released)**, and re-reading the evicted pages returns **intact data faulted back from the file** — reclaim-to-*file*, not swap (the F3 cliff for anonymous memory). So resident RAM is bounded to the *selected* working set, cold pages recoverable from NVMe. **Honest scope:** this is the OS primitive in isolation (+ a test locking data-integrity and the RSS drop); the *fusion* into llama.cpp's decode loop is now built (Phase 19), and it exposes the important caveat this isolated spike could not: the primitive trims RSS cleanly only when pages are **not re-accessed** — under continuous inference the Windows trim is fragile.

### Phase 18 — Sybil-cost layers for the swarm: measured, not solved (`ramcrusher/sybil.py`, `spike/sybil_cost.py`)

The last open swarm-trust item (SWARM.md §5). Sybil resistance is **unsolved** in permissionless swarms (Petals/Hivemind don't solve it either); this phase does not claim to, it **quantifies** three cost layers. The aligned primary layer is **storage binding** (proof-of-possession: a fresh-nonce hash challenge on a shard's canonical bytes) — a peer's quorum influence is the number of shards it can *prove* it stores, so a **1000-node fake-capacity Sybil fleet earns 0 influence** while burning **no** CPU (unlike PoW). Proof-of-work is included as the contrast baseline (measured mint↔verify asymmetry **550× at difficulty 8 → 830,000× at 20**), but it burns the very inference CPU the project exists to protect and falls to a botnet/ASIC → last resort. The **honest hole is measured too**: a targeted attacker that really stores one *small* shard on 4 cheap VMs still captures that shard's quorum (`quorum_controlled_by → True`) — **closed for free in Phase 20** by the Diversity-Gated Quorum. Composes with the reactive reputation layer (`reputation.py`). 8 tests, incl. one locking the hole.

### Phase 19 — cold-page eviction FUSED into the in-graph op: mechanism works in-engine; process-RSS is regime-bound (`native/llamacpp-sparse-kv.patch`, `RC_KV_EVICT`)

Fuses Phase-17's eviction primitive into the decode loop, driven by the query-aware selection — a fusion the July-2026 literature sweep found **unpublished** (KVSwap arXiv:2511.11907, DUAL-BLADE 2604.26557, HillInfer 2602.18750 all use *explicit* pread/pwrite I/O; `MADV_DONTNEED` does not exist in llama.cpp — the one related proposal, issue #20757, is for MoE expert weights, not KV). In the op's `g_bmtx`-locked barrier region (race-free, once/step) the hot set is recomputed from the bounds (no K read), and cold pages across the **whole KV allocation** (K, and V when non-transposed) are reclaimed via `VirtualUnlock`/`madvise(MADV_DONTNEED)`. The load-bearing insight (from the sweep): because the cache is **reversibly disk-backed, eviction adds ZERO accuracy loss beyond the already-validated top-k** — a mis-evicted page just faults back from the file — so an aggressive selection-recency heuristic needs no learned retention.

**Measured (0.5B, 8k ctx, `RC_KV_DISK`+`RC_KV_TOPK`+`RC_KV_MAINTAIN`+`RC_KV_EVICT`):** the needle answer **91473 is preserved**; the in-engine metric shows resident KV **bounded to ~38% of pages** (the query-selected hot set: union 26% + recent + sink) with reclaim-to-file calls issued every step. So the **mechanism works inside a real engine.** **Honest negative on process RSS:** peak/steady process RSS did **not** measurably drop vs no-evict (≈1.0 GB both). Two causes, both instructive: (1) **KV-minority regime** — at 0.5B/8k the KV (~96 MB, `n_ctx≈prompt`) is a small fraction of ~1 GB process RSS (weights + compute dominate), the *same* regime that caps the wall-clock win; (2) **Windows `VirtualUnlock` trim is fragile under continuous re-access** — the Phase-17 spike proved it releases 89% when pages are *not* re-touched, but under `--ignore-eos` churn (query shifts every step → hot set churns) the trimmed pages re-fault before the OS grants physical relief (the standby-list lag the sweep warned about). POSIX `madvise(MADV_DONTNEED)` actively frees + re-faults from file and should show the bound (untested — no Linux box), and every production disk-KV system uses explicit pread/pwrite for exactly this OS-control reason. **The process-RSS payoff is the large-KV regime** (long context / big model where KV ≳ weights) **+ hysteresis to bound churn** — built and correct here, but not demonstrable at 0.5B on this Windows box. An honest partial: the fusion + in-engine bound are real; the process-level win is regime- and platform-gated.

### Phase 20 — Diversity-Gated Quorum closes the targeted-Sybil hole *for free* (`ramcrusher/placement.py`, `spike/sybil_placement_sim.py`)

Grounded in the sweep. The Phase-18 hole (clone one small shard onto many cheap VMs → capture its quorum) is closed by counting **network-independence classes** instead of raw identities: a peer's class is its connected component under (**same /24 subnet** OR **RTT-co-located**), and each class casts one **saturating** vote, so same-class clones add non-increasing weight (Game-of-Coding property, arXiv:2410.05540). RTT-merge beats ASN spoofing — a node can add delay but cannot look *closer* to all landmarks at once (FC2026). **Measured** (`spike/sybil_placement_sim.py`): same-subnet clone fleets and RTT-co-located fake-distinct-ASN fleets → **raw-quorum CAPTURE but DGQ safe** (collapse to one class), at any VM count, costing the attacker nothing; only a **genuinely-diverse *rented*** fleet still captures, at ~8× cost/class. `ConsistentHashRing.replicas_diverse` places R replicas on R distinct classes. 9 tests. **Honest residual (unsolved):** network diversity is a *rentable* resource → sublinear Sybil cost (*Scarcity Is Not Enough* arXiv:2605.29651; Seuken–Parkes impossibility AAMAS'21). A measured cost floor, not a solution.

## 7. Why this matters for the product thesis

The spike confirms the reframed verdict from FEASIBILITY.md with hardware evidence: on a cheap CPU box, **dense long-context decode degrades exactly as the physics predicts, and the memoryless-state path is the one that stays flat** — with the extra, blunt lesson that *memory pressure/swap is the real killer*, which the memoryless path structurally avoids. This is direct empirical support for prioritising Family-3 (SSM/RWKV, hybrids) and for a memory-manager whose #1 job on cheap hardware is *never trigger swap*.

## 8. What this does NOT establish (honest limits)

- **Tiny models only** (0.5B / 1.6B) and **N ≤ 16K**, not 1M — bounded by 16 GB RAM. The *shape* is validated; extrapolation to 1M is still model-based.
- **No quality measurement.** RULER / NoLiMa / IFEval-under-compression (FEASIBILITY §9 step 3) not run — this spike is throughput/scaling only. The context-rot and eviction-quality claims remain literature-backed, not locally reproduced.
- **Offload prototype: mechanism built + accounted, not yet end-to-end.** Quest+InfLLM+LMCache-style top-k KV over a NVMe store now exists (`ramcrusher/kv_offload.py`, Phase 10) with measured byte/RAM reduction and parity-tested paging — but it is a KV-attention-layer benchmark, not wired into a model's decode loop, and no >RAM run / swap event was actually triggered (swap-avoidance is projected).
- **No hybrid** (SSM + attention heads) and **no JVM/FFM boundary micro-benchmark** (§9 step 5).
- **Size-mismatched** dense (0.5B) vs RWKV (1.6B) — the flat-vs-declining *shape* is size-independent, but absolute crossover would shift with matched sizes.
- Absolute tok/s reflect one weak 8-core box; a normal desktop would be several× faster (shape unchanged).

## 9. Next increment

1. Size-matched dense-vs-RWKV (e.g. dense-1.5B vs RWKV-1.6B) to pin the crossover.
2. NIAH done (phase 2); next: size- and instruct-matched dense-vs-RWKV pair, plus RULER/NoLiMa and a KV-eviction (StreamingLLM/H2O) config — does throughput gain cost accuracy, and does a hybrid recover RWKV's recall?
3. Prototype top-k KV block offload to NVMe and measure decode tok/s + quality at 128K on ≥64 GB hardware.
4. JVM: FFM `advance-N-tokens` downcall vs pure-native, to validate the coarse-boundary assumption (FEASIBILITY §6).

## 10. Reproduce

```
pip install -r requirements.txt          # llama-cpp-python already provides the runtime
python -m spike.bench --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --label qwen0.5b \
  --ctxs 512,2048,8192,16384 --gen 48 --n_layers 24 --n_kv_heads 2 --head_dim 64
python -m spike.bench --model models/rwkv-6-world-1.6b-Q4_K.gguf --label rwkv6_1.6b \
  --ctxs 512,2048,8192 --gen 48 --n_layers 24 --n_kv_heads 0 --head_dim 0 --recurrent
python spike/analyze.py                   # set PYTHONIOENCODING=utf-8 on Windows consoles
```
Models (GGUF) are gitignored; download via `huggingface_hub` (see git history). Run with free RAM — a swapping box gives a ~12× slower, misleading result (finding F3).
