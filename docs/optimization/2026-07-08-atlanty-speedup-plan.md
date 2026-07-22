> **Note (2026-07-22):** the retrieval/serving code this plan optimizes now lives
> split across `service/` (generic, shared by every tenant) and
> `integrations/atlanty/` (Atlanty's own schema/persona), per the multi-tenancy
> refactor. The speed-up techniques below still apply; only the module paths moved.

# Atlanty RAG — Speed-up Plan (keep quality, CPU-only), 2026-07-08

Grounded in a July-2026 web tech sweep (`workflows: atlanty-speedup-tech-sweep`) + our own
Phase-0 measurements. Every item is tagged CPU-fit, quality-risk, effort, priority, and a source.

## The physics (why the levers are what they are)

Measured (proxy box): **7B** prefill 18 t/s / decode 6.6 t/s (TTFT@1024ctx ~57s); **3B** prefill
40 / decode 8.3 (TTFT@1024 ~25s, **@256 ~6s**). Two independent costs:

- **TTFT = prefill of the whole prompt.** Streaming can't hide it. Prefill ∝ prompt tokens.
- **Answer time = decode t/s × answer tokens.** Streaming hides this (reads at reading speed).

**The load-bearing honest insight:** ordinary prefix caching only reuses a *contiguous leading*
match — it recovers the static **system prompt**, but the **retrieved-doc portion sits in the
middle and re-prefills every query**. That doc-prefill is the *dominant, uncacheable* TTFT cost.
So the biggest wins **shrink the doc context** (rerank + budget + a Russian-dense tokenizer),
not just cache it.

**Verified now:** our installed `llama-cpp-python` reports `AVX2=1` and **no AVX512** — a generic
wheel. On the client's Zen4 (AVX-512/VNNI/BF16) a native rebuild is the single biggest *free*
prefill win (historically up to ~10× prompt-eval vs pre-AVX-512; source: justine.lol/matmul,
llamafile #450).

## Module × optimization matrix

### M1 — Ingest/ETL + Index (`service/etl.py`, `store.py`)
| Technique | Prio | Gain | Quality | Source |
|---|---|---|---|---|
| Incremental reindex by `UpdatedAt` | next/low | freshness, no serving cost | none | eng. judgement |
| **Contextual Retrieval** (LLM-prepend chunk context at ingest) | next/med | 49% fewer retrieval failures, up to 67% with BM25+rerank → lets you keep FEWER chunks | quality+ | Anthropic |
| Late chunking (long-ctx embedder, needs dense retriever) | later/high | ~10-12% retrieval acc on anaphora | quality+ (index-time only) | blog/research, directional |

### M2 — Retrieval (`retriever.py`) — **shrink the prompt = cut prefill**
| Technique | Prio | Gain | Quality | Source |
|---|---|---|---|---|
| **Cross-encoder rerank → keep top 3-5** (BGE-reranker-v2-m3 278M, or **Qwen3-Reranker-0.6B** Apache-2.0, multilingual/RU) | **now/med** | retrieved-doc prefill falls ~linearly (e.g. 20→4 chunks) | quality-positive (precision↑) | FlagEmbedding; Qwen3-Reranker |
| FlashRank (ONNX INT8, CPU) as the fast reranker impl | now/med | sub-20ms/50 candidates on CPU (blog, unverified) | small distilled models | FlashRank |

### M3 — Selection/Budget (`policy.py`, `window.py`, `budget.py`)
| Technique | Prio | Gain | Quality | Source |
|---|---|---|---|---|
| **Hard small context budget (~256-400 tok), fewer/shorter chunks** | **now/low** | ~linear: 1024→256 ≈ 2.5-4× lower TTFT (matches our 25s→6s) | medium risk: over-trim drops evidence | our measurement |
| LLMLingua-2 extractive compression (110M mBERT, CPU, multilingual) | later/high | paper 1.6-2.9× e2e at 2-5× compression; **net CPU win NOT guaranteed** | medium (token-drop) | LLMLingua-2 |

### M4 — Prompt build (`rag.py`)
| Technique | Prio | Gain | Quality | Source |
|---|---|---|---|---|
| **Static-prefix-first ordering** (system+template strictly first, `--system-prompt-file`) | **now/low** | enables prefix-cache to skip system-prompt prefill (docs: up to ~93% on a fully-cached prefix; RAG-realistic = only the static share) | lossless | llama.cpp #8947, #24587 |
| "Answer ONLY from context, concise" prompt + tight stops + low temp | **now/low** | contains small-model rambling/code-switch (we saw 7B drift to Chinese) | quality+ | our E2E demo |

### M5 — Generation core (`llm.py` + llama.cpp) — **decode + prefill engine**
| Technique | Prio | Gain | Quality | Source |
|---|---|---|---|---|
| **Native AVX-512/VNNI/BF16 rebuild** (`CMAKE_ARGS=-DGGML_NATIVE=on pip install --no-binary`) — verify `AVX512=1` in system_info | **now/low** | up to ~10× prompt-eval / ~2.8× overall vs AVX2 wheel on Zen4 (we confirmed we're on AVX2) | lossless | justine.lol; llamafile #450 |
| **imatrix-calibrated Q4_K_M** on Russian/domain text | now/low | 0 runtime cost; ~10-30% PPL recovery of the Q4 gap | quality+ | arXiv 2601.14277 |
| **Prompt-lookup (n-gram) decoding** (`LlamaPromptLookupDecoding`) | **now/med** | free decode speedup ∝ how much the answer echoes retrieved RU text (great for extractive RAG) | lossless (exact verify) | llama-cpp-python |
| Speculative decoding (Qwen2.5-0.5B/1.5B draft for 7B), target KV = f16 | next/med | ~1.5-3× decode if acceptance high; CPU-uncertain | lossless | llama.cpp #21453 (Apr 2026) |
| `-b/-ub` sweep (128/256/512/1024) via llama-bench | next/med | up to ~2× prefill in some setups; case-specific | lossless | llama.cpp #23262 |
| **ik_llama.cpp** fork (rewritten CPU GEMM `iqk_mul_mat`) benchmark vs mainline | later/high | self-reported 150-350% matmul / 5-7× I-quants (prefill win) | lossless kernels | ikawrakow/ik_llama.cpp |
| Chunk-level position-independent KV reuse (CacheBlend/RAGCache/CacheClip) | later/high | large RAG-prefill cuts *in papers* (GPU testbeds; NOT in mainline) — the only thing that could cache the doc-middle | minor approx loss | research 2026 |

### M6 — Serving/Runtime (`app.py`)
| Technique | Prio | Gain | Quality | Source |
|---|---|---|---|---|
| **Warm single model in FastAPI lifespan + warmup gen + single-flight (semaphore)** | **now/low** | kills cold-start; steady TTFT; no two prefills contend on 4 vCPU | none | eng. judgement + scout |
| **Threads: `-t 4` decode, `-tb 4` prefill; no oversubscription; no NUMA** | **now/low** | avoids over-thread regression | lossless | notes.suhaib.in; llamafile #450 |
| **Cross-request static-prefix KV reuse** (persistent ctx; or llama-server subprocess with `cache_prompt`/`--cache-ram` low, build > b8185) | now/med | removes recurring system-prompt prefill | lossless | llama.cpp #13606, #20572 |
| **Semantic answer cache** in front (embed query → match → return cached answer) | **now/med** | hit ~3-8ms vs 25-57s full path; club traffic is repetitive (blog 40-65% hit) | medium: false hit → wrong answer (tune threshold, seed FAQ) | GPTCache/Redis |
| Persist static-prefix KV to disk (`save_state`/slot save) for first-request + restart | next/med | first request also skips system-prefix prefill | lossless | llama.cpp #18244 |

### M7 — Memory-safety (swap=0)
| Technique | Prio | Gain | Quality | Source |
|---|---|---|---|---|
| **`--cache-ram` LOW (1024-2048) or 0; n_ctx capped; n_parallel=1; cgroup MemoryMax + restart watchdog** | **now/low** | prevents OOM-kill (8192 default cache-ram can starve KV) | none | llama.cpp #20574 |
| **KV-quant `q8_0` (`-ctk q8_0 -ctv q8_0`)** if KV tight | next/low | ~50% KV RAM, near-lossless (+~0.004 PPL) | near-lossless | arXiv quant eval |

### M8 — Model choice (RU quality vs CPU speed) — **the single biggest combined lever**
| Technique | Prio | Gain | Quality | Source |
|---|---|---|---|---|
| **Russian-dense-tokenizer interactive model: RuadaptQwen3-4B-Instruct** (+48k RU tokens, Q4_K_M ~2.5GB) — A/B vs **QVikhr-3-4B** | **next/med** | "up to ~100% faster" RU gen — ~half tokens/RU-word cuts **both** prefill+decode | validate on RU golden set (Ruadapt unbenchmarked) | RefalMachine/RuadaptQwen3 |
| **Quality/batch tier: T-lite-it-2.1 8B** (Qwen3 arch, Cyrillic-dense tok, Apache-2.0) at Q5_K_M/Q6_K | now/low | Ru Arena Hard 83.9 / ruIFeval 75.9 — best RU that fits | production, benchmarked | T-Bank/T-Tech |
| GigaChat 3.1 Lightning (10B-A1.8B MoE, MIT) — ~1.8B active → decodes like ~3B | later/high | vendor: >Qwen3-4B quality, <Qwen3-1.7B speed; MTP up to 40% faster | emerging; MoE footprint vs 8GB — gate on RAM/ik_llama | Sber/Habr |
| T-pro-it-2.0 32B — **offline eval-golden only** (Q4 ~19-20GB > 15GB, won't serve) | later | RU quality ceiling for eval/distillation | peer-reviewed EACL 2026 | T-Bank arXiv Dec 2025 |
| **Avoid**: KTransformers/AMX (Intel-only), PowerInfer-2 (phone), AWQ/GPTQ (no CPU kernels), IQ4_XS on mainline (slower on CPU), q4_0 KV (dequant overhead) | — | redirect effort | — | scout |

## Prioritized roadmap

**NOW (free/low-effort, lossless or quality-positive) — do before integration:**
1. Native **AVX-512 rebuild** of llama-cpp-python on the VM (verify `AVX512=1`). *(biggest free prefill win)*
2. **Rerank → top 3-5 chunks** (Qwen3-Reranker-0.6B / BGE-v2-m3 / FlashRank) + **hard ~256-400 tok budget**. *(biggest structural TTFT cut)*
3. **Static-prefix-first prompt** + **warm single model + single-flight** + **threads 4/4** + **OOM budget** (`--cache-ram` low, cgroup MemoryMax).
4. **imatrix Q4_K_M** on Russian text; **"answer only from context, concise"** prompt + tight stops.
5. **Prompt-lookup decoding** (free, lossless, RAG-apt).
6. **Semantic answer cache** (repeats bypass everything).

**NEXT (medium-effort):**
7. **RU-dense tokenizer model** (RuadaptQwen3-4B interactive / T-lite-it-2.1 8B batch) — validate RU quality on a golden set. *(biggest combined lever)*
8. Speculative decoding (draft 0.5B) for the batch tier; `-b/-ub` sweep; disk KV persist for returning users; KV-quant q8_0 if tight.

**LATER (high-effort / research):**
9. ik_llama.cpp head-to-head (prefill); CacheBlend-style chunk-KV reuse (the only lever that touches doc-prefill); GigaChat MoE if RAM grows.

## Projected latency (PROJECTION — validate by measurement on the VM)

Combining NOW items (native AVX-512 + rerank-to-~256-tok + RU-dense-tokenizer + prompt-lookup +
prefix-cached system prompt), from the measured 3B baseline (TTFT@256 ~6s, 200-tok answer ~24s):
- **TTFT ≈ 2-3s** (AVX-512 prefill ~2× × RU-tokenizer ~2× on an already-small context) — feels responsive with streaming.
- **200-token answer ≈ 8-12s** (RU-tokenizer fewer tokens + prompt-lookup/speculative decode).
- A 7B quality tier stays batch-only (or interactive only with rerank+cache).
These are projections to confirm; the honest ceiling remains weights+CPU (no GPU) — none of this
raises the *model* ceiling, only latency/quality-per-token.

## Sources
llama.cpp discussions/issues #8947, #13606, #18244, #20572, #20574, #21453, #23262, #24587;
justine.lol/matmul & mozilla-ai/llamafile #450; arXiv:2601.14277 (quant eval); Anthropic Contextual
Retrieval; FlagEmbedding BGE-reranker-v2-m3; Qwen3-Reranker; FlashRank; LLMLingua-2; ik_llama.cpp;
RefalMachine/RuadaptQwen3; T-Bank T-lite-it-2.1 / T-pro-it-2.0 (arXiv Dec 2025); GigaChat 3.1
Lightning (Sber). Full structured findings: workflow `atlanty-speedup-tech-sweep` journal.


## Update 2026-07-08 (implementation of the NOW block)
All 6 NOW items are implemented in `service/` (rerank, hard budget, static-prefix prompt + warm +
single-flight + OOM, imatrix recipe + strict RU prompt + tight stops, prompt-lookup, semantic cache)
and the AVX-512 build is forced in `Dockerfile.rag`. **Empirical correction:** prompt-lookup decoding
measured SLOWER on the dev CPU in an E2E test (20.6s vs 12.3s) — set **default OFF** (`RAG_PROMPT_LOOKUP=0`),
enable only if a VM measurement shows a win (matches the scout's 'CPU-uncertain'). The strict
'answer exactly X if unknown' prompt backfired on the 3B (hashtags + contradiction) → softened to a
concise 'only-from-context, always Russian, no hashtags' prompt; grounded RU answers are now clean.
