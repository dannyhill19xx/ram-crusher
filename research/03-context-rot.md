<!-- Generated from deep-research workflow. Adversarial verification: {'CONFIRMED': 11, 'REVISED': 1}. -->
# Context Degradation as a Quality Problem

*Feasibility-study research note — long-context inference on cheap, CPU-first hardware. Compiled 2026-07-05.*

## TL;DR

Long context is not "solved" as a quality problem, independent of memory or speed. Every controlled study to date finds that measured task accuracy falls as input length grows — well before the advertised context window is reached, and even when the correct evidence is guaranteed to be present [1][2][3][4][5]. This matters for a CPU-first design: the KV cache that dominates RAM is *also* full of tokens that dilute attention, so relevance-based selection / compression / eviction is a candidate for a **double win** — smaller footprint *and* equal-or-better quality. The evidence that compression at least **preserves** quality at moderate budgets is strong and replicated [6][7][8]; the stronger claim that relevance selection **recovers or exceeds** full-context quality is established for query-aware prompt compression and retrieval [11][12][4] but **contested** for aggressive KV eviction, where robustness degrades with length and is method-dependent [9][10].

---

## 1. The evidence base for degradation

### 1.1 "Lost in the middle" (Liu et al., TACL 2024) — position, established

The foundational result. On multi-document QA and synthetic key-value retrieval, accuracy follows a **U-shape** over the position of the relevant document: highest when it is first or last, worst in the middle [1].

- GPT-3.5-Turbo, 20-document setting: **75.8%** (gold doc first) → **53.8%** (middle) → **63.2%** (last) — a **22.0-point** best-to-worst gap [1].
- The kicker: the middle-position score (53.8%) is **below** GPT-3.5-Turbo's **closed-book** accuracy of **56.1%** — i.e., burying the answer mid-context is worse than giving the model *no documents at all* [1].
- Models tested: GPT-3.5-Turbo (+16K), Claude-1.3 (+100K), MPT-30B-Instruct, LongChat-13B(16K). The effect held even for the explicitly long-context variants [1].

**Status: established and widely replicated.** Caveat on currency: these are 2023 models; newer models have flatter (but not flat) curves — see §1.4.

### 1.2 RULER (Hsieh et al., 2024) — "effective" vs. claimed length, established

RULER extends NIAH into 13 tasks across four categories — **retrieval** (single/multi-key/multi-value/multi-query NIAH), **multi-hop tracing** (variable tracking), **aggregation** (common/frequent words), and **QA** (SQuAD/HotpotQA with distractors) — at 4K→128K [2]. "Effective length" = the longest length at which a model beats the reference threshold (Llama2-7B @ 4K = **85.6%**) [2].

Despite near-perfect *vanilla* NIAH, almost all models degrade sharply with length, and effective length is far below the advertised window:

| Model | Claimed window | RULER effective length | Degradation (8K → 128K) |
|---|---|---|---|
| GPT-4 | 128K | **64K** | 96.3% → 81.2% (−15.1) [2] |
| Command-R | 128K | 32K | — [2] |
| Yi-34B | 200K | 32K | 92.2% → 77.3% (−14.9) [2] |
| Mixtral | 32K | 32K | 92.1% → 44.5% (−47.6) [2] |
| Mistral-7B | 32K | 16K | — [2] |
| Together-7B / LongChat-7B / LongAlpaca-13B | 32K | ≤4K / <4K | — [2] |
| LWM-7B | 1M | <4K | — [2] |

Headline: of the 17 models evaluated — all claiming **≥32K** — only about half sustain acceptable quality at 32K [2].

### 1.3 NoLiMa (Modarressi et al., ICML 2025) — kill the lexical shortcut, established

NoLiMa argues standard NIAH is too easy because the needle shares surface words with the query; it builds needle/question pairs with **minimal lexical overlap** so the model must infer a latent association [3]. Effective length = longest length still above **85% of the model's own short-context base score**. Collapse is dramatic:

| Model | Claimed | NoLiMa effective length | Base → 32K score |
|---|---|---|---|
| GPT-4o | 128K | 8K | **99.3% → 69.7%** (−29.6) [3] |
| Claude 3.5 Sonnet | 200K | 4K | — [3] |
| Llama 3.3 70B | 128K | 2K | 97.3% → 42.7% [3] |
| Llama 3.1 405B | 128K | 2K | — [3] |
| Gemini 1.5 Pro | 2M | 2K | 92.6% → 48.2% [3] |
| Gemini 1.5 Flash | 1M | <1K | — [3] |

At 32K, **10 of 12 models fall below 50% of their own short-context baseline** [3]. So even the best-case retrieval task collapses one to two orders of magnitude below the advertised window once you remove the keyword-matching crutch.

### 1.4 "Context rot" (Chroma, Hong/Troynikov/Huber, July 2025) — current frontier models, established direction

Chroma tested **18** state-of-the-art models (incl. GPT-4.1, Claude 4, Gemini 2.5, Qwen3) and reports that **all of them** get less reliable as input length grows — even on trivial tasks like text replication — and that degradation is **continuous, not a cliff**, appearing far below the window limit [4]. Three mechanisms it isolates:

- **Needle-question similarity:** as embedding cosine similarity between question and needle drops, accuracy degrades faster with length [4] — the same effect NoLiMa demonstrates [3].
- **Distractors and haystack structure:** distractors hurt more at length; models can even do *better* on shuffled than coherent haystacks [4].
- **The load-bearing systems finding:** on **LongMemEval**, models score **higher when fed only the relevant excerpts than when fed the full conversation history** [4]. This is direct evidence that *less, relevant* context beats *more, raw* context — the linchpin of §2.

*Currency/rigor caveat:* the primary report page was not machine-fetchable at compile time (HTTP 403); the qualitative findings above are confirmed across the report's own summary and multiple secondaries [4][13]. Per-length accuracy tables (secondaries cite drops of ~30–50% between ~10K and ~100K tokens on NIAH-style tasks) should be read off the primary report before being quoted as hard numbers [13].

### 1.5 Length alone hurts, even with perfect retrieval (Du et al., 2025) — decouples the cause

Critical for a RAG/CPU design: with **gold evidence guaranteed in-context**, accuracy still declines as total context length grows (models incl. Llama-3-8B, Mistral-7B, Claude-3) [5]. Implication: the problem is not only *finding* the evidence — **raw length itself** dilutes the model's ability to use it, so better retrieval alone cannot fully fix long-context quality [5]. (I could confirm the qualitative claim and model set from the primary PDF but not per-length percentages; treat the direction as established, the magnitudes as to-be-verified.)

**What is established vs. contested here:** That accuracy degrades with length, below the advertised window, across positions, tasks, and model generations — **established** (5 independent lines of evidence [1][2][3][4][5]). The precise magnitude for *any specific 2026 model at a specific N* is **model- and task-specific** and should be measured, not assumed.

---

## 2. Linchpin: does relevance-based selection/compression/eviction recover or preserve quality?

Two distinct claims, with different evidence strength:

### 2.1 "Preserves quality" (≈ full context) — established at moderate budgets

- **H2O** (Zhang et al., NeurIPS 2023): keeping a small set of high-attention "heavy-hitter" tokens plus recent tokens lets the KV cache shrink **up to 5× with no accuracy degradation** across OPT/LLaMA/GPT-NeoX (6.7B–175B) on HELM and lm-eval-harness [6].
- **SnapKV** (Li et al., 2024): a **1024-token** budget gives **~92% cache compression with negligible accuracy loss** on LongBench [7]. Independently corroborated by **FastKV**, which measures SnapKV's average LongBench drop at **<1.46% at 10% retention** and **<0.76% at 20%**, and **<0.69% / <0.19%** at 512 / 2048-token budgets vs. full KV [8].

**Status: established** — at *moderate* compression, attention-guided eviction is effectively lossless on standard long-context suites [6][7][8].

### 2.2 "Recovers/exceeds" full context — established for query-aware compression & retrieval

- **LongLLMLingua** (Jiang et al., ACL 2024): question-aware, coarse-to-fine prompt compression **outperforms the full uncompressed prompt** — **+17.1% average** (and **up to +21.4%** on NaturalQuestions) while using **~4× fewer tokens** on GPT-3.5-Turbo, plus up to **94% cost reduction** on LooGLE [11]. The authors attribute the gain to *mitigating lost-in-the-middle by raising key-information density* [11].
- **Retrieval meets long context** (Xu et al., NVIDIA, 2024): a **4K** model with simple retrieval augmentation **matches a fine-tuned 16K** model on long-context tasks at far less compute; retrieval also **improves even 32K models**, and RA-Llama2-70B-32K beats GPT-3.5-turbo-16k on 9 long-context tasks [12].
- **Chroma LongMemEval**: relevant-excerpt context **beats** full-history context [4] (§1.4).

**Status: established that selecting for relevance can beat brute-force full context** on retrieval/QA/memory tasks [11][12][4]. Mechanism is consistent with §1.5: fewer distractors → less attention dilution.

### 2.3 Where it is contested / breaks

- **Aggressive KV eviction degrades.** Compactor reports that at **25% retention**, SnapKV and PyramidKV keep only **~74% of full-cache score** (vs. 93% for the newer method) [9]. So the "lossless" story of §2.1 is budget-dependent; push the budget down to fit small RAM and quality drops.
- **Eviction is fragile at length and method-dependent.** "Taming the Fragility of KV Cache Eviction" shows existing methods degrade as context lengthens; even a strong baseline (CriticalKV) "drops substantially" at 10% cache on 128K-context Llama-3.1-8B / Qwen2.5-32B, whereas robustness-hardened variants stay near-lossless [10]. Failure modes: eviction from *local/partial* attention scores during block-prefill (unrepresentative signals), and **broken positional integrity** from non-contiguous surviving tokens [10].
- **Evaluation-protocol dependence.** Much of the rosy eviction literature uses **query-aware** eviction (the question is known before compression). Under harder **query-agnostic / multi-query** protocols — closer to a KV-cache reused across turns — measured quality is worse [10]. For a CPU chat/agent workload that reuses one cache across many turns, the query-agnostic numbers are the honest ones.
- **"Exceeds full context" is not universal.** It holds where distractors dominate (RAG, long memory) [11][12][4]; on tasks needing genuine full-context synthesis, removing tokens can only hurt. The general claim "eviction beats full cache" is **emerging/contested**, not established.

### 2.4 Bottom line for the CPU-first design

Relevance-based selection is *at worst* quality-neutral at moderate budgets [6][7][8] and *at best* quality-positive on the retrieval/memory/RAG tasks that dominate practical long-context use [11][12][4] — while cutting the exact KV-cache RAM that a CPU-first box is short on. The open risk is the **aggressive-budget × long-N × query-agnostic** corner [9][10], which is precisely the regime a cheap box is pushed into. That corner is **under-measured for the small/quantized models** likely to run on CPU — none of the quality studies above target that hardware class. **This is the gap the spike must close.**

---

## 3. Metrics for the follow-up empirical spike

Measure quality on a **compression-ratio × context-length grid**, always against three baselines: **full-context**, **no-context/closed-book** (to detect below-baseline collapse, per §1.1), and **RAG/retrieval** (per §2.2).

**Synthetic diagnostics (control the failure mode):**
- **RULER** — all 13 tasks / 4 categories at 4K→128K; report each model's **effective length** vs. the 85.6% threshold [2].
- **NIAH variants** — vanilla + multi-key / multi-value / multi-query [2].
- **NoLiMa** — low-lexical-overlap needles to avoid the keyword shortcut that inflates NIAH; report effective length at the 85%-of-base threshold [3].
- **Position sweep** — the lost-in-the-middle curve: accuracy vs. gold position; report best–worst gap and whether worst < closed-book [1].
- **Context-rot controls** — needle-question similarity sweep (cosine bins), distractor count, coherent-vs-shuffled haystack, repeated-words replication [4].
- **Perfect-retrieval length sweep** — gold evidence fixed in context, vary total length, to isolate length-only degradation [5].

**Task-level evals (real workloads):**
- **LongBench** — 16 datasets, 6 categories (single-/multi-doc QA, summarization, few-shot, synthetic, code) [8][10].
- **LongMemEval** — conversational memory; run the **focused-excerpt vs. full-history** contrast explicitly [4].
- **HELMET** / multi-hop QA (HotpotQA) / query-based summarization for synthesis-heavy tasks not captured by retrieval [1][12].

**Compression-specific curves (the load-bearing spike output):**
- **Quality-retention vs. KV budget** — accuracy as % of full-cache score at 512/1024/2048/4096 tokens and at 10/20/25/50% retention (report the point where retention crosses ~95% and ~90%) [7][8][9].
- **Query-aware vs. query-agnostic** eviction under the same budget — the gap is the honest cost of cache reuse across turns [10].
- **Reliability, not just mean** — report variance / worst-case across seeds and positions; Chroma's core message is that degradation shows up as *unreliability* before it shows up in the mean [4].

---

## Contested-vs-established summary

| Claim | Status |
|---|---|
| Accuracy falls with length, below the advertised window, across models/generations | **Established** [1][2][3][4] |
| Advertised context window ≫ measured "effective" length | **Established** [2][3] |
| Degradation persists even with perfect retrieval (length itself hurts) | **Established (direction)**; magnitudes to verify [5] |
| Attention-guided eviction is ~lossless at moderate budgets | **Established** [6][7][8] |
| Query-aware compression / retrieval can *beat* full context on RAG/QA/memory | **Established** [11][12][4] |
| KV eviction *generally* matches-or-exceeds full cache | **Contested / task-dependent** [9][10] |
| Aggressive budgets (≤25%) at long N stay lossless | **False as stated** — degrades [9][10] |
| Quality behavior of aggressive eviction on small/quantized CPU-class models | **Unknown — the spike's job** |

---

## ⚠️ Post-verification corrections
Adversarial fact-check flagged the following claims. Treat the corrected statements below as authoritative over the body text above.

- **[REVISED]** 11. LongLLMLingua's question-aware compression outperforms the full prompt by 17.1% on average (up to 21.4% on NaturalQuestions) using ~4x fewer tokens on GPT-3.5-Turbo.
  - **Correction:** LongLLMLingua improves over the full prompt by up to 21.4% on NaturalQuestions (17.1% in an earlier arXiv version) with ~4x fewer tokens on GPT-3.5-Turbo. Both numbers are NaturalQuestions maxima from different paper versions; there is no reported '17.1% average across datasets.' The directional claim (question-aware compression beats the full prompt at ~4x compression) is sound.
  - *Evidence:* LongLLMLingua (arXiv 2310.06839; ACL 2024). The current/published abstract states 'in the NaturalQuestions benchmark, LongLLMLingua boosts performance by up to 21.4% with around 4x fewer tokens.' The 17.1% figure is the earlier arXiv-version 'up to' value ON NaturalQuestions (later revised to 21.4%), not a cross-dataset average. No 'average 17.1%' figure appears in the abstract/intro.

---

## Sources (this note)

[1] Lost in the Middle: How Language Models Use Long Contexts (Liu et al., TACL 2024) — https://arxiv.org/abs/2307.03172 (primary) — U-shaped position curve; GPT-3.5-Turbo 75.8%/53.8%/63.2% at first/middle/last (20 docs); 22.0-pt gap; middle 53.8% below closed-book 56.1%; models tested.
[2] RULER: What's the Real Context Size of Your Long-Context Language Models? (Hsieh et al., 2024) — https://arxiv.org/abs/2404.06654 (primary) — Effective vs claimed length table (GPT-4 64K/128K, Yi-34B 32K/200K, etc.); 85.6% threshold; ~half of 17 models fail at 32K; 8K->128K degradation figures; four task categories.
[3] NoLiMa: Long-Context Evaluation Beyond Literal Matching (Modarressi et al., ICML 2025) — https://arxiv.org/abs/2502.05167 (primary) — Effective lengths (GPT-4o 8K, Claude 3.5 Sonnet 4K, Llama 3.3 70B / Gemini 1.5 Pro 2K); GPT-4o 99.3->69.7 at 32K; 10/12 models below 50% of base at 32K; 85%-of-base threshold.
[4] Context Rot: How Increasing Input Tokens Impacts LLM Performance (Hong, Troynikov, Huber; Chroma, 2025) — https://research.trychroma.com/context-rot (primary) — 18 frontier models all degrade with length; needle-question similarity and distractor effects; LongMemEval focused-excerpt beats full-history (relevance-beats-raw evidence).
[5] Context Length Alone Hurts LLM Performance Despite Perfect Retrieval (Du et al., 2025) — https://arxiv.org/abs/2510.05381 (primary) — Accuracy declines with length even with gold evidence present; decouples length effect from retrieval quality; models Llama-3-8B, Mistral-7B, Claude-3.
[6] H2O: Heavy-Hitter Oracle for Efficient Generative Inference (Zhang et al., NeurIPS 2023) — https://arxiv.org/abs/2306.14048 (primary) — Attention-guided KV eviction gives up to 5x cache reduction with no accuracy degradation across OPT/LLaMA/GPT-NeoX on HELM and lm-eval-harness.
[7] SnapKV: LLM Knows What You are Looking for Before Generation (Li et al., 2024) — https://arxiv.org/abs/2404.14469 (primary) — ~92% compression at 1024-token budget with negligible accuracy loss on LongBench; quality preservation at moderate budgets.
[8] FastKV: KV Cache Compression for Fast Long-Context Processing (2025) — https://arxiv.org/abs/2502.01068 (primary) — Independent corroboration of SnapKV retention: <1.46% drop at 10% retention, <0.76% at 20%, <0.69%/<0.19% at 512/2048 budgets vs full KV; StreamingLLM/H2O degrade more.
[9] Compactor: Calibrated Query-Agnostic KV Cache Compression with Approximate Leverage Scores (2025) — https://arxiv.org/abs/2507.08143 (primary) — Contested/aggressive-budget evidence: at 25% retention SnapKV and PyramidKV retain only ~74% of full-cache score.
[10] Taming the Fragility of KV Cache Eviction in LLM Inference (2025) — https://arxiv.org/abs/2510.13334 (primary) — Eviction robustness degrades with context length and is method-dependent; strong baselines drop substantially at 10% cache on 128K models; local-attention and positional-integrity failure modes; query-agnostic vs query-aware protocol gap.
[11] LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression (Jiang et al., ACL 2024) — https://arxiv.org/abs/2310.06839 (primary) — Question-aware compression beats full prompt: +17.1% avg, up to +21.4% on NaturalQuestions, ~4x fewer tokens on GPT-3.5-Turbo; 94% cost cut on LooGLE; mitigates lost-in-the-middle.
[12] Retrieval meets Long Context Large Language Models (Xu et al., NVIDIA, 2024) — https://arxiv.org/abs/2310.03025 (primary) — Retrieval-augmented 4K matches fine-tuned 16K; retrieval improves even 32K models; RA-Llama2-70B-32K beats GPT-3.5-turbo-16k on 9 long-context tasks (relevance beats raw length).
[13] WinBuzzer: 'Context Rot' New Study Reveals Why Bigger Context Windows Don't Magically Improve LLM Performance (2025) — https://winbuzzer.com/2025/07/22/context-rot-new-study-reveals-why-bigger-context-windows-dont-magically-improve-llm-performance-xcxwbn/ (secondary) — Secondary corroboration of Chroma findings and named models; reported ~30-50% NIAH drops between ~10K-100K tokens; multi-turn 90%->51% figure (flagged secondary).
