# Best-practices review of our RAG sidecar + variant-B model decision (2026-07-09)

Reviewed our just-built "NOW-block" sidecar against July-2026 best practices (GitHub repos + papers,
web-verified) and our own self-critique. Legend: ✅ done in this pass · ⏭ deferred (NEXT/LATER).

## What the field confirmed we got RIGHT (no change)
- **Over-fetch → narrow**: retrieve k=20 → rerank → keep top few. Matches RAGFlow/anything-llm/LlamaIndex. (anything-llm topN default = 4.)
- **FlashRank on CPU**: cross-encoder rerank cost is negligible in an LLM-dominated pipeline — a controlled 2026 CPU benchmark measured **+31 ms mean (0.3% of end-to-end)** reranking 16→8 of a 20k-chunk corpus. So rerank should be **default-ON**, not optional.
- **RRF (k=60)** is the right fusion if/when we add dense retrieval.
- **Single-flight, warm model, native AVX-512, small context for TTFT, OOM budget** — all on-consensus for CPU/swap-0.

## Gaps found → FIXED this pass ✅ (commit f2f397a)
1. **Reranker was an *English* model** (`ms-marco-MiniLM-L-12-v2`) → **multilingual** `ms-marco-MultiBERT-L-12` (Apache-2.0, torch-free). English cross-encoders mis-score Russian (out-of-domain, worse cross-lingual). **QUALITY (RU).**
2. **No rerank score threshold** → added `rerank_min_score`: drop weak chunks; if none survive, empty context → the model abstains. Cross-encoder scores are calibrated enough to threshold on (bi-encoder cosine is not). **QUALITY + SAFETY.**
3. **Semantic cache was domain-blind** (key = query only) → keyed by **(query, domain scope)**; a D1 answer is never served to a D2 query. Documented breach pattern (TrueFoundry, vCache). **SAFETY.**
4. **Cache served/stored unsafe answers** → **never cache when `fresh=true`**; never cache empty/abstain answers. **SAFETY.**
5. **FIFO eviction** → **LRU** (FIFO is worst-in-class for hit rate). 
6. **256-token context was over-squeezing** → **448** (+ n_ctx 2048). Mature repos send 3–8 *full* chunks; clipping snippets into 256 tokens starves grounding. **QUALITY (grounding).**
7. **Prompt filler/code-switch** → stronger "**only from context, no extrapolation, stop after the facts, always Russian**" prompt + abstain clause. **QUALITY + SAFETY.**

## Gaps DEFERRED (ranked) ⏭
- **NEXT — Hybrid retrieval (BM25 + dense, RRF k=60)**: our single biggest remaining *quality* gap — we're lexical-only, which the field treats as half a retriever (dense recovers paraphrase/synonym misses BM25 drops). We already load `fastembed` for the cache, so add a dense index over the same chunks and RRF-fuse (keep BM25 weighted high for RU proper nouns/codes). Medium effort.
- **NEXT — Cache hardening**: add **TTL + index-version in the key + flush on reindex** (staleness bug: we reindex from a DB); a **Stage-2 binary LLM/NLI verifier** `J(query, cached_q, cached_answer)→APPROVE/REJECT` (temp 0) — the field's top false-hit defense (vCache/Asteria/Redis), which lets us *lower* the threshold to raise hit-rate safely; an **exact-match layer first** (normalize→exact) for zero-false-hit repeats.
- **NEXT — RU-dense-tokenizer model (this is variant B, below)** — the single biggest combined speed+quality lever.
- **LATER — Faithfulness post-check** (entailment/self-consistency) on the interactive path; per-entry **adaptive cache thresholds** (vCache `delta` error bound).

## ⚠️ License finding (decision-critical, verified)
**`Qwen/Qwen2.5-3B-Instruct` is `qwen-research` — NON-COMMERCIAL.** (Qwen's own blog: "all … except the 3B and 72B … are Apache-2.0.") Our scale-test 3B GGUF is exactly this — it **must not ship** for a paid club. Commercial-safe alternatives: **Qwen2.5-7B (Apache)**, **Qwen3-4B-Instruct-2507 (Apache)**, and the RU-adapted models below (all Apache-2.0).

## Variant B — verified RU-dense-tokenizer model decision
The Russian speed lever = a Russian-dense tokenizer (fewer tokens per RU word → ~linearly less prefill AND decode, plus more RU text per context). Stock Qwen fragments Cyrillic badly (~3.9 tok/word measured on Ukrainian; arXiv 2605.24718).

| Tier | Model | HF GGUF | Size (Q4_K_M) | License | Why |
|---|---|---|---|---|---|
| **Interactive** | **RuadaptQwen3-4B-Instruct** | `RefalMachine/RuadaptQwen3-4B-Instruct-GGUF:Q4_K_M` | **2.49 GB** | **Apache-2.0** | extended cl100k **+48k RU tokens** → "up to ~100% faster" RU gen (≈2× fewer tokens/RU-word); Qwen3-4B base; non-thinking Instruct. Gen: temp 0.0–0.3, top_p 0.85–0.95, rep_penalty 1.0 for RAG. |
| **Quality/batch** | **T-lite-it-2.1** | `t-tech/T-lite-it-2.1-GGUF` (q4_k_m 5.03 GB) | 5.03 GB | **Apache-2.0** | Qwen3-8B base, **Ru Arena Hard 83.9 / ruIFeval 75.9**; "optimized tokenizer" (RU fertility not first-party-quantified for T-lite); non-thinking; requires temp+presence_penalty each call. |

Rejected: **QVikhr-3-4B** (Apache, good RU **but stock Qwen3 tokenizer → NO speed gain**); **T-pro-it-2.0/2.1** (32B, Q4 ~20 GB > VM); **Qwen2.5-3B** (non-commercial). Caveat (Doklady 2025): tokenizer adaptation lowers fertility but can cause MERA/MMLU forgetting (LEP mitigates) → **validate RU quality on a golden set**.

**Rollout (variant B) — status:**
- ✅ config profiles added (`ruadapt-qwen3-4b`, `t-lite-2.1`); `qwen2.5-3b` flagged non-commercial.
- ✅ **tokenizer fertility MEASURED** (`spike/ru_tokenizer_fertility.py`, club-like RU): stock Qwen2.5 **2.73 tok/word** vs **RuadaptQwen3-4B 1.73** and **T-lite-it-2.1 1.73** → **1.58× fewer tokens** (both) → ~1.58× less prefill+decode on Russian + 1.58× more RU per context. (Honest: below the vendor "up to 2×", which is context-length-dependent.)
- ⏭ **end-to-end GGUF latency/quality bench → run on the VM.** The 2.49 GB GGUF download here was impractically slow (~7 MB/min unauthenticated). On the VM (has bandwidth + is the target): `huggingface-cli download RefalMachine/RuadaptQwen3-4B-Instruct-GGUF Q4_K_M.gguf`, set `RAG_MODEL=ruadapt-qwen3-4b RAG_MODEL_PATH=.../Q4_K_M.gguf`, then `python -m spike.atlanty_latency` + `spike.atlanty_rag_eval` A/B vs current. Expected ≈1.5× RU speedup + commercial-safe Apache license + likely better RU quality (validate — adaptation can cause forgetting).
- Gen params for RuadaptQwen3-4B: temp 0.0–0.3, top_p 0.85–0.95, repetition_penalty **1.0 for RAG**; non-thinking Instruct (do not use the separate Hybrid variant).

Sources: RAGFlow/kotaemon/anything-llm docs; FlashRank; clouatre-labs/rag-reranking-benchmarks; vCache (arXiv:2502.03771); Redis LangCache; TrueFoundry cache-key; arXiv:2605.24718 (tokenizer tax); RefalMachine & t-tech HF cards; qwenlm.github.io/blog/qwen2.5 (license); Doklady S1064562425700395.
