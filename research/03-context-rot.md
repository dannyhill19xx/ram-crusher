<!-- Generated from deep-research workflow. Adversarial verification: {'CONFIRMED': 9, 'REVISED': 2, 'REFUTED': 1}. -->
## Context Degradation as a Quality Problem: Evidence Base and the Case for Relevance-Based Selection

**Feasibility study input — CPU-first long-context inference. Compiled 2026-07.**

### Why this note matters for the CPU-first thesis

On cheap, CPU-first hardware the binding constraint for long context is memory capacity and memory *bandwidth* for the KV cache, not FLOPs. The natural mitigations — sparse attention, KV-cache eviction, and prompt/context compression — are usually justified on efficiency grounds. This note asks the orthogonal question: what do they do to **answer quality**? The short version: (1) long context is *already* a quality problem even on frontier GPU models with the full context present, so we are not trading away pristine quality; and (2) there is solid evidence that relevance-based selection can be quality-neutral-to-positive on retrieval/QA workloads — but contested evidence that naive eviction silently breaks instruction-following. Both must be measured, not assumed.

---

## 1. The evidence base: long context degrades quality before it hits the window limit

### 1.1 Positional bias — "Lost in the Middle" (Liu et al., TACL 2024)

The foundational result. On multi-document QA, accuracy is a U-shaped function of where the relevant document sits: highest at the start/end, lowest in the middle. For GPT-3.5-Turbo with 20 documents, accuracy falls from **75.8% (relevant doc first) to 53.8% (middle) — a 22.0-point drop** — recovering to 63.2% at the end; with 30 documents (16K model) the swing is **73.4% → 50.9% (middle), a 22.5-point drop** [1]. Some models are flatter (Claude-1.3 varied only ~3.1 points), showing the effect is model-dependent, not universal [1]. Query-aware contextualization can nearly eliminate it in the synthetic key-value task (45.6% worst-case → near-perfect) [1]. Takeaway: **position of relevant information, independent of how much is present, moves accuracy by ~20 points.**

### 1.2 Effective context ≪ advertised context — RULER (Hsieh et al., 2024)

RULER extends needle-in-a-haystack (NIAH) with multi-key/multi-value/multi-query needles plus multi-hop tracing and aggregation tasks. Across 17 models, "**almost all models exhibit large performance drops as context length increases**" despite near-perfect vanilla NIAH [2]. Using Llama2-7B's 4K score (**85.6%**) as the passing threshold, the measured **effective** lengths fall far below claims [2]:

| Model | Claimed | Effective (RULER) |
|---|---|---|
| GPT-4 | 128K | 64K |
| Command-R (35B) | 128K | 32K |
| Yi-34B | 200K | 32K |
| Mixtral 8x7B | 32K | 32K |
| Mistral 7B | 32K | 16K |
| ChatGLM 6B | 128K | 4K |
| LWM 7B | 1M | <4K |

Only ~half of the models sustained performance at 32K [2].

### 1.3 Beyond literal matching — NoLiMa (Modarressi et al., ICML 2025)

Vanilla NIAH lets models cheat via lexical overlap between question and needle. NoLiMa removes that overlap so the model must infer a latent association. Of 12 models claiming ≥128K context, at 32K **10 of 12 dropped below 50% of their own short-context baseline** [3]. Even the best case, GPT-4o, fell from a **99.3% base to 69.7% at 32K** [3]. NoLiMa defines "effective length" as the longest context retaining **≥85% of base score**. In the July-2025 update (v3), a newer model, GPT-4.1, still showed an **effective length of ~16K (vs. claimed 1M) and dropped below 65% at 128K** [3]. This isolates the mechanism: degradation is worst precisely when retrieval cannot lean on surface keyword matches.

### 1.4 It is a reasoning problem, not just a retrieval problem — "Context Length Alone Hurts" (2510.05381, Oct 2025)

The most pointed recent result. The gold information is placed and *provably retrievable*, yet longer context still degrades downstream accuracy. On Llama-3.1-8B at **30K tokens** with essay-style distractors: MMLU **−24.2%** (63.2% → 39%), HumanEval **−47.6%** (57.3% → 9.7%), a synthetic variable-summation task **−85%** (96% → 11%); Mistral-v0.3-7B lost **34.2%** on GSM8K [4]. Crucially, the degradation persists even when distractor tokens are replaced with **whitespace (7–48% drop)** or **fully masked (≥7.9% drop)** [4]. And the model *did* retrieve correctly — Llama-3.1-8B produced exact-match evidence on **970/1000 MMLU problems** while accuracy fell 24.2% [4]. Conclusion: sheer context length degrades *reasoning* even when retrieval is perfect.

### 1.5 "Context rot" — Chroma technical report (Hong, Troynikov, Huber, July 2025)

The study that popularized the term. Across **18 current models** (incl. GPT-4.1, Claude 4/Opus 4, Gemini 2.5, Qwen3), spanning **8 input lengths × 11 needle positions ≈ 194,480 LLM calls**, every model degraded as input length grew, and — the key nuance — **non-uniformly** [5]. Degradation accelerates as needle↔question semantic similarity drops; worsens with distractors; and shows a "stark" gap on LongMemEval between *focused* inputs (only relevant content) and *full* inputs (relevant + irrelevant) [5]. Even trivial text-replication accuracy fell with length [5]. Note the vendor context (Chroma sells retrieval infrastructure); the report's value is the breadth and the *relative/non-uniform* framing, not a single headline percentage — I did not find a single canonical "X% drop" number and treat that as **not established** [5].

**Established across §1:** positional bias and length-driven quality loss are robust and replicated on frontier models with full context present; effective context is routinely a fraction (⅛–½) of advertised context [1][2][3][4][5]. **Contested/unknown:** the dominant *mechanism* (attention dilution vs. softmax normalization vs. training-length distribution) and any universal magnitude.

---

## 2. Linchpin claim: does relevance-based selection/compression/eviction RECOVER or preserve quality vs. full context?

**Claim under test:** feeding the model a smaller, relevance-selected context (via retrieval, prompt compression, or KV eviction) is at least quality-neutral, and can be quality-*positive*, relative to dumping the full context in. The evidence is **mostly supportive for retrieval/QA workloads, and genuinely contested for instruction-heavy/agentic workloads.**

### 2.1 Supporting evidence — selection improves, not just preserves, quality

- **Prompt compression that raises accuracy (LongLLMLingua, ACL 2024).** Question-aware compression of the prompt **improved GPT-3.5-Turbo accuracy on NaturalQuestions by up to 21.4% while using ~4× fewer tokens**, and explicitly *mitigates* lost-in-the-middle by raising the density/position quality of key information [9]. This is the strongest "recovery beats full context" result: less context, higher accuracy.
- **Retrieval matches long context at a fraction of the tokens (Xu et al., 2310.03025).** On a 7-task long-context suite, LLaMA2-70B with only **4K context + retrieval scored 36.02, essentially matching the 16K full-context baseline (36.78)**; adding retrieval to the 32K model still helped (**37.36 → 39.60, +2.24**) while running "much faster" [10]. Selection recovers most of the quality of a 4× larger window.
- **Relevance-aware reordering recovers positional loss (Found in the Middle, 2403.04797).** A plug-and-play positional method (no fine-tuning) recovered accuracy lost to position bias: on key-value retrieval Vicuna-7B jumped **36.24% → 79.96% (+43.72 points)**; multi-document QA +3.2 points, with per-scenario gains up to +13.4 [12]. Confirms that *how* selected context is arranged is itself a quality lever.
- **KV eviction preserving quality (H2O, NeurIPS 2023; SnapKV, 2024).** H2O rests on measured **>95% attention sparsity at inference**, retains ~20% of the KV cache (recent + "heavy-hitter" tokens), and the authors report **up to ~20× KV reduction with comparable generation quality** and up to 29× throughput [6]. SnapKV, selecting clustered important positions per head, reports **negligible NIAH accuracy loss** and "comparable performance across 16 long-sequence datasets" while giving **3.6× faster generation and 8.2× better memory at 16K**, scaling to **380K tokens on one A100-80GB** [7]. An independent reproduction (FastKV) puts SnapKV's **average degradation below 1.46% at 10% KV retention and below 0.76% at 20%** [13].

### 2.2 Contested / cautionary evidence — selection is not free

- **"The Pitfalls of KV Cache Compression" (2510.00231, Oct 2025)** is the sharpest counterweight. Evaluating **StreamingLLM, SnapKV, TOVA, H2O, and K-Norm on Llama-3.1-8B and Qwen2.5-14B** with multi-instruction (IFEval-style) prompts, it finds that compression "promises … negligible loss" but in realistic multi-instruction settings some instructions "**degrade much more rapidly … effectively causing them to be completely ignored,**" and demonstrates **system-prompt leakage** as a concrete failure — with degradation driven by method choice, instruction ordering, and eviction bias [11]. The "lossless" claims of §2.1 are thus **benchmark-specific**: they hold on retrieval/NIAH/QA and break on instruction-following.
- **StreamingLLM caveat (ICLR 2024).** It stabilizes perplexity to **4M tokens** via attention-sink + sliding window, but the authors are explicit that it **does not expand the context window — middle tokens are discarded** [8]. It preserves *fluency/streaming*, not *recall of evicted content*; it is not evidence that eviction preserves task quality that depends on the middle.

### 2.3 Verdict

- **Established:** For retrieval- and QA-shaped tasks, relevance-based selection/compression can match or *beat* full context while cutting tokens/KV several-fold [7][9][10][13], and reduces the position bias documented in §1 [9][12]. This is the pro-CPU result: the memory-bandwidth win does not require sacrificing quality on these workloads, and may improve it by removing distractors.
- **Contested:** Whether eviction is "near-lossless" in general. It is not — instruction-following, multi-instruction, and system-prompt integrity can degrade sharply and *silently* under the same methods [11].
- **Unknown (for us):** Behavior of query-aware eviction on *agentic/tool-use* traces; interaction of eviction with aggressive CPU-side quantization; and the effective-length numbers for our specific target models on our specific tasks.

---

## 3. Concrete quality metrics for the follow-up empirical spike

Measure quality as a function of **context length** and **compression/eviction ratio**, always against a full-context control. Report *curves*, not single points, and an **effective-length** figure.

**A. Controlled probes (mechanism + effective length)**
- **RULER** — run the 13-task suite (single/multi-key/multi-value/multi-query NIAH, multi-hop variable tracing, aggregation, QA) at 4K/8K/16K/32K/64K/128K; report **effective length** using a fixed threshold (RULER uses Llama2-7B@4K = 85.6%) [2].
- **NIAH variants** — vanilla NIAH (ceiling check) *and* **NoLiMa** (no lexical overlap → forces latent-association retrieval; report effective length at **≥85% of base score**) [3]; sweep **needle↔question semantic similarity**, **distractor count/type**, and **11 needle positions** to reproduce the U-shape [1][5].
- **Perfect-retrieval reasoning probe** — gold document guaranteed present; measure MMLU / GSM8K / HumanEval accuracy vs. length to separate *retrieval* failure from *reasoning* failure, and log exact-match retrieval alongside accuracy [4].

**B. Task-level / realistic evals**
- **LongBench / LongBench v2, HELMET, ∞Bench** — multi-doc QA, summarization, code, synthetic recall at graded lengths.
- **LongMemEval** — report the *focused-vs-full* gap (relevant-only vs. relevant+irrelevant input) as a direct measure of distractor sensitivity [5].
- **Downstream QA** — NaturalQuestions / multi-doc QA to reproduce the LongLLMLingua and Retrieval-meets-Long-Context comparisons (does our selection match full context at ¼ tokens?) [9][10].

**C. Compression/eviction-specific quality gates** (the part standard long-context benches miss)
- **Quality retention vs. full-context baseline** at matched compression ratios (e.g., 10% / 20% / 50% KV retention); target the SnapKV bar (<~1.5% drop at 10%) as a pass/fail line [7][13].
- **Instruction-following under compression — IFEval** on multi-instruction prompts; track per-instruction *ignore rate* and **system-prompt-leakage** incidents — the failure modes that look fine on NIAH but break in deployment [11].
- **Position robustness** — best-vs-worst-position accuracy gap, before and after any relevance reordering, to quantify recovery [1][12].

**Primary metrics to report:** accuracy-vs-length curve; effective length (two thresholds: RULER-85.6%, NoLiMa-85%-of-base); quality retention at each compression ratio; instruction-ignore/leakage rate; and best-vs-worst position gap. Secondary: tokens/KV saved, and (for the CPU thesis) achieved memory-bandwidth and latency reduction at each quality tier.

---

### Currency note (2026-07)
The core references remain the standard citations as of mid-2026. Newer frontier models have pushed effective lengths up but **not eliminated** the effect: the July-2025 NoLiMa update still measured GPT-4.1's effective length at ~16K vs. a claimed 1M [3], and the Oct-2025 "Context Length Alone" and "Pitfalls of KV Cache Compression" papers show the quality and compression-safety questions are still open research, not settled engineering [4][11].

---

## ⚠️ Post-verification corrections
Adversarial fact-check flagged the following claims. Treat the corrected statements below as authoritative over the body text above.

- **[REVISED]** H2O reports over 95% attention sparsity at inference, retains ~20% of the KV cache, and claims up to ~20x KV reduction with comparable generation quality and up to 29x throughput.
  - **Correction:** H2O's KV/memory reduction is roughly 5x (>5x with a <20% cache budget), not ~20x. All other figures (>95% sparsity, ~20% retention, comparable quality, up to 29x throughput) are correct.
  - *Evidence:* H2O (Zhang et al., NeurIPS 2023, arXiv:2306.14048). Confirmed: attention 'over 95% sparse at inference time'; retains 20% of the KV cache; 'comparable performance' to full cache; throughput improved 'up to 29x' (vs DeepSpeed/HF). But the paper states '<20% KV cache budget (i.e., more than 5x memory reduction)' - the KV/memory reduction is ~5x, NOT ~20x. Retaining 20% of the cache is by definition a 5x reduction, so '20x KV reduction' is internally contradictory and wrong.
- **[REVISED]** SnapKV reports negligible needle-in-a-haystack accuracy loss with 3.6x faster generation and 8.2x better memory at 16K; an independent FastKV reproduction measured its average degradation below 1.46% at 10% KV retention and below 0.76% at 20%.
  - **Correction:** SnapKV's own claims (negligible NIAH loss, 3.6x speed, 8.2x memory at 16K) are confirmed. The FastKV cross-check shows SnapKV degradation is small (~0.6-1.8 pts) but reported over fixed token budgets (512, 2048), not '% retention'; the exact '<1.46% at 10%' / '<0.76% at 20%' figures could not be verified and partly conflict with FastKV's ~1.79 at the low budget.
  - *Evidence:* SnapKV (Li et al., NeurIPS 2024, arXiv:2404.14469) confirms the core figures verbatim: 'negligible accuracy drop in the Needle-in-a-Haystack test', '3.6x increase in generation speed and 8.2x enhancement in memory efficiency' at 16K input. However, the FastKV reproduction detail (arXiv:2502.01068) does not cleanly match: FastKV reports SnapKV LongBench degradation of ~1.79 at KV budget 512 and ~0.60 at budget 2048 on Llama-3.1-8B, and uses fixed token budgets, not '% KV retention'. So the specific thresholds 'below 1.46% at 10%' and 'below 0.76% at 20%' are not directly supported (the ~10%-equivalent budget shows ~1.79%, exceeding 1.46%).
- **[REFUTED]** Found in the Middle's plug-and-play positional method raised Vicuna-7B key-value retrieval accuracy from 36.24% to 79.96%, a 43.72-point gain, without fine-tuning.
  - **Correction:** Found in the Middle is a training-free positional-attention calibration method, but it does not report a Vicuna-7B key-value-retrieval gain of 36.24%->79.96%. Its actual reported improvements are up to ~15 percentage points on NaturalQuestions/SynthWiki multi-doc QA (Vicuna NQ avg ~60.4 -> ~63.1). The quoted numbers are misattributed to this paper.
  - *Evidence:* 'Found in the Middle' (Hsieh et al., ACL 2024 Findings, arXiv:2406.16008). The calibration method is correctly described as training-free/plug-and-play ('a pure inference method, so there is no need to do training'). But the paper's experiments are on NaturalQuestions and SynthWiki multi-document QA (with Vicuna-7b-v1.5-16k and tulu-2-7b), NOT a synthetic UUID key-value-retrieval task. Its headline improvement is 'up to 15 percentage points' (e.g., Vicuna NQ average 60.39 -> 63.07). The specific figures 36.24% -> 79.96% (+43.72) do not appear in the paper and far exceed its stated maximum gain; they appear misattributed (the UUID key-value-retrieval task belongs to Liu et al. / later calibration papers).

---

## Sources (this note)

[1] Lost in the Middle: How Language Models Use Long Contexts (Liu et al., TACL 2024) — https://arxiv.org/abs/2307.03172 (primary) — Positional U-shape; GPT-3.5 22.0/22.5-point start-vs-middle drops at 20/30 docs; key-value retrieval and query-aware contextualization results.
[2] RULER: What's the Real Context Size of Your Long-Context Language Models? (Hsieh et al., 2024) — https://arxiv.org/abs/2404.06654 (primary) — Effective vs claimed context table (GPT-4 64K, Yi-34B 32K, LWM <4K, etc.); Llama2-7B@4K=85.6% threshold; ~half of models fail at 32K.
[3] NoLiMa: Long-Context Evaluation Beyond Literal Matching (Modarressi et al., ICML 2025) — https://arxiv.org/abs/2502.05167 (primary) — 10/12 models below 50% of baseline at 32K; GPT-4o 99.3%->69.7%; effective length = >=85% of base; GPT-4.1 effective ~16K, <65% at 128K (v3, July 2025).
[4] Context Length Alone Hurts LLM Performance Despite Perfect Retrieval (2510.05381, Oct 2025) — https://arxiv.org/abs/2510.05381 (primary) — With gold retrievable: Llama-3.1-8B at 30K loses 24.2% MMLU, 47.6% HumanEval; whitespace 7-48%, masked >=7.9%; 970/1000 exact-match retrieval despite accuracy loss.
[5] Context Rot: How Increasing Input Tokens Impacts LLM Performance (Chroma technical report, Hong/Troynikov/Huber, July 2025) — https://research.trychroma.com/context-rot (primary) — 18 models incl GPT-4.1/Claude 4/Gemini 2.5/Qwen3; ~194,480 calls (8 lengths x 11 positions); non-uniform degradation; needle-question similarity, distractors, LongMemEval focused-vs-full gap, text-replication failures. (Vendor report.)
[6] H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs (Zhang et al., NeurIPS 2023) — https://arxiv.org/abs/2306.14048 (primary) — >95% attention sparsity; ~20% KV retention; claimed up to ~20x KV reduction with comparable quality; up to 29x throughput.
[7] SnapKV: LLM Knows What You are Looking for Before Generation (Li et al., 2024) — https://arxiv.org/abs/2404.14469 (primary) — Negligible NIAH accuracy loss; 3.6x generation speed and 8.2x memory at 16K; up to 380K tokens on one A100-80GB; comparable across 16 datasets.
[8] Efficient Streaming Language Models with Attention Sinks (Xiao et al., ICLR 2024) — https://arxiv.org/abs/2309.17453 (primary) — Attention-sink + sliding window stabilizes perplexity to 4M tokens; explicit caveat that it discards middle tokens and does not expand the context window.
[9] LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression (Jiang et al., ACL 2024) — https://arxiv.org/abs/2310.06839 (primary) — Question-aware compression improves NaturalQuestions accuracy up to 21.4% with ~4x fewer tokens; mitigates lost-in-the-middle (compression can beat full context).
[10] Retrieval meets Long Context Large Language Models (Xu et al., 2023) — https://arxiv.org/abs/2310.03025 (primary) — LLaMA2-70B 4K+retrieval (36.02) ~ 16K baseline (36.78); 32K+retrieval (39.60) > 32K (37.36); retrieval selection matches/beats larger windows.
[11] The Pitfalls of KV Cache Compression (2510.00231, Oct 2025) — https://arxiv.org/abs/2510.00231 (primary) — Contested-claim counterweight: StreamingLLM/SnapKV/TOVA/H2O/K-Norm cause some instructions to be ignored and system-prompt leakage on multi-instruction prompts (Llama-3.1-8B, Qwen2.5-14B).
[12] Found in the Middle: How Language Models Use Long Contexts Better via Plug-and-Play Positional Encoding (2024) — https://arxiv.org/abs/2403.04797 (primary) — Relevance-aware positional method recovers position loss: Vicuna-7B key-value 36.24%->79.96% (+43.72), multi-doc QA gains up to +13.4, no fine-tuning.
[13] FastKV: KV Cache Compression for Fast Long-Context Processing (2502.01068, 2025) — https://arxiv.org/abs/2502.01068 (primary) — Independent reproduction quantifying SnapKV degradation below 1.46% at 10% KV retention and below 0.76% at 20% (secondary attribution for SnapKV numbers).
