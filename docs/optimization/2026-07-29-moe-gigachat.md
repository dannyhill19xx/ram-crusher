# 2026-07-29 — MoE on CPU: GigaChat3.1-10B-A1.8B vs the dense tiers

> **CORRECTED 2026-07-30** — three claims below were wrong or incomplete; see
> [2026-07-30-moe-corrections.md](2026-07-30-moe-corrections.md) for the measurements.
> 1. The speed comparison mixed cache states (cold MoE vs warm 7B). Warm-vs-warm the MoE
>    advantage is **larger**: +105 % prefill / +161 % decode, not +93 %/+105 %.
> 2. "MLA (small KV, so long context is cheap)" is **wrong for this model**: 56.6 MB per 1k
>    tokens vs the 7B's 57.3 MB — a 1.4 % difference. Its long-context edge is the 262 k
>    trained window, not a cheaper cache.
> 3. **It does not fit the 8 GB production VM** (6.47 GB of weights against a 6.50 GB budget
>    leaves −0.47 GB for KV). Needs ≥12 GB. This gates the whole recommendation.

The largest untapped lever identified in the July-2026 tech sweep, taken. Same box as
[the AVX-512 write-up](2026-07-29-avx512-and-budget.md): i7-1165G7 (4c/8t, AVX512F/VNNI),
16.8 GB, GPU-less. All generation numbers via `llama-bench` from the official
`llama-b10176-bin-win-cpu-x64` build (AVX-512 dispatch, `-t 8`), which is the configuration
[the same day's measurements](2026-07-29-avx512-and-budget.md) showed to be fastest here.

## Why MoE is the CPU lever

Decode is memory-bandwidth-bound: tok/s ≈ bandwidth ÷ bytes-read-per-step. A Mixture-of-Experts
model reads only its *active* experts per token, so a 10.7 B model with 1.8 B active decodes
like a ~2 B dense model while having a 10.7 B model's capacity. This project's own `calc/` model
has predicted exactly this since the feasibility phase — `ModelProfile.active_weight_bytes`
exists for it — and no served profile had ever used it.

## The candidate

`ai-sage/GigaChat3.1-10B-A1.8B-GGUF`, Q4_K_M, 6.47 GB, **MIT**, first-party GGUF. Metadata read
from the file: arch `deepseek2`, 26 blocks, 64 experts (4 used + 1 shared), MLA
(`kv_lora_rank` 512, K 576 / V 512, `head_count_kv` 1), trained context 262 144.

Chosen over Qwen3-30B-A3B (~18 GB Q4 — does not fit this box's RAM) and gpt-oss-20b (~12 GB,
weak Russian). It hits three of this project's constraints at once: MoE (cheap decode), MLA
(small KV, so long context is cheap), and a Russian-native tokenizer.

## Speed, measured

`llama-bench -p 512 -n 32 -t 8 -r 4` (the 3B row is `-r 2` from the same session):

| model | file | params | prefill pp512 t/s | decode tg32 t/s |
|---|---|---|---|---|
| Qwen2.5-3B dense (interactive tier) | 1.95 GiB | 3.40 B | **59.86 ± 0.15** | 10.62 ± 1.61 |
| Qwen2.5-7B dense (**current `RAG_MODEL` default**) | 4.36 GiB | 7.62 B | 25.38 ± 1.78 | 7.33 ± 0.12 |
| **GigaChat3.1 MoE** | 6.02 GiB | **10.67 B** | **48.88 ± 1.56** | **15.04 ± 3.32** |

Against the 7B quality tier it currently replaces: **prefill +93 %, decode +105 %** — while
being a *larger* model. It also out-decodes the 3B (+42 %) at three times the 3B's size, which
is the MoE property doing exactly what the bandwidth model says it should.

The MoE decode sample is noisy (±3.32, from scattered expert gather and mmap paging). Taking the
pessimistic end — MoE worst 11.7 vs the 7B's best 7.45 — the decode win is still **+57 %**, so
the conclusion does not depend on the noise.

The 3B keeps the prefill crown (59.9 vs 48.9): prefill activates *all* experts, so a 10.7 B MoE
prefills like a large dense model. It still beats the 7B at prefill by 93 %, which is the
comparison that matters for replacing the quality tier.

## The tokenizer multiplies the win on Russian

Tokens for the same Russian text (180 words: the club corpus + the standard RU sample), measured
with each model's own tokenizer:

| tokenizer | vocab | tokens | tokens/word | vs Qwen |
|---|---|---|---|---|
| Qwen2.5 | 151 643 | 564 | 3.13 | 1.00× |
| **GigaChat3.1** | 128 013 | **367** | **2.04** | **0.65×** |

**35 % fewer tokens for identical Russian text.** Both prefill and decode cost scale with token
count, so this multiplies the throughput win rather than adding to it:

| | 7B dense | GigaChat MoE | ratio |
|---|---|---|---|
| prefill, Qwen-token-equivalent | 25.38 | 48.88 × 1.53 = **74.8** | **2.9×** |
| decode, Qwen-token-equivalent | 7.33 | 15.04 × 1.53 = **23.0** | **3.1×** |

**DERIVED, not directly measured**: the product of two independent measurements (tok/s and
fertility). The honest reading is "≈3× faster on Russian work"; an end-to-end RU latency A/B on
a real customer corpus is the confirmation, and it has not been run.

## Quality gate: passed, but the gate is coarse

New suite `bench/answers.py` — retrieval metrics are model-independent, so nothing in the
harness could previously judge a model swap. It grades real generated answers on 6 RU questions
whose facts are in the retrieved corpus: fact present, Cyrillic share (catches the code-switching
this project observed on the 7B), false abstention (catches the empty-context bug found the same
day), forbidden content.

| model | answer_accuracy | ru_ratio | false_abstain_rate | forbidden_rate |
|---|---|---|---|---|
| Qwen2.5-3B | 1.00 | 1.00 | 0.00 | 0.00 |
| **GigaChat3.1 MoE** | **1.00** | **1.00** | **0.00** | **0.00** |

Both at ceiling, so this **proves the absence of a catastrophe, not superiority**. Six questions
is 0.17 of resolution. GigaChat's answers were noticeably terser ("2026-08-01 в 19:00" vs a full
sentence), which is a latency bonus — fewer output tokens — and a style change a customer should
sign off on.

## Also fixed: the never-swap guard under-counted KV by 4×

Found while writing the MoE's `ModelProfile`. `ModelProfile.dtype_bytes` is the **KV cache**
element size (weights are passed separately as `weight_bytes`), and every entry in
`service/config.py` declared `0.5` — int4 — while the service runs llama.cpp with its default
f16 KV and sets no `-ctk/-ctv`. So `MemoryBudget`, the guard whose entire purpose is refusing a
context that would swap, computed a KV cache 4× smaller than the one being allocated:

| model | n_ctx | guard believed | actually allocated |
|---|---|---|---|
| Qwen2.5-7B | 2 048 | 29.4 MB | 117.4 MB |
| Qwen2.5-7B | 32 768 | 469.8 MB | 1 879 MB |
| Qwen2.5-7B | 131 072 | 1 879 MB | 7 516 MB |

Harmless at the shipped `n_ctx=2048` in absolute terms; at the context lengths this project
*exists for*, the guard would have authorised a context that OOMs the box. Corrected to 2.0 for
every served profile, with `tests/test_service_model_profiles.py` pinning the invariant and
asserting the fix made the guard **stricter** (a "fix" that loosens a safety guard is a bug).

## Recommendation, and what is deliberately NOT done

GigaChat3.1 MoE dominates the 7B on every axis measured — prefill, decode, model size, Russian
tokenizer efficiency, licence (MIT vs Apache-2.0), trained context (262 k vs 32 k). It should
replace `qwen2.5-7b` as the quality tier.

**The default is NOT flipped in this commit.** Six golden questions with both models at ceiling
is not enough evidence to change what a paying customer's deployment loads. The profile is added
and the switch is one env var:

```bash
RAG_MODEL=gigachat3.1-10b-a1.8b \
RAG_MODEL_PATH=models/GigaChat3.1-10B-A1.8B-q4_K_M.gguf \
RAG_CHAT_FORMAT=            # empty: use the GGUF's own template, NOT chatml
```

What would justify flipping the default:
1. A wider RU golden set (≥30 questions incl. abstain cases, multi-fact, and long documents from
   the legal appliance) with GigaChat ≥ the 7B.
2. An end-to-end TTFT/answer-latency A/B on a real customer corpus, confirming the derived ≈3×.
3. A re-measurement on the **Zen4 production VM** — different microarchitecture *and* only
   4 vCPU, where 6.02 GiB of weights against `RAG_RAM_BUDGET_GB=8` leaves much less headroom
   than the 7B's 4.36 GiB.
4. Customer sign-off on the terser answer style.

## Strategic tension worth naming

This project's in-graph sparse-KV work (`native/llamacpp-sparse-kv.patch`) explicitly falls back
to dense for **MLA**. So adopting an MLA model sidelines the native-KV research track *for that
model*: MLA already compresses KV by construction — measured here at 1 088 elements per layer per
token against the 8 192 a 32-head per-head cache would need — which is a large part of what the
sparse-KV work was buying. That is an argument for the fast-follower framing
[docs/POSITIONING-AND-FOCUS.md](../POSITIONING-AND-FOCUS.md) already chose, and against
re-investing in the custom kernel for this model.

## Reproduce

```bash
python -c "from huggingface_hub import hf_hub_download as d; d('ai-sage/GigaChat3.1-10B-A1.8B-GGUF','GigaChat3.1-10B-A1.8B-q4_K_M.gguf',local_dir='models')"
llama-bench -m models/GigaChat3.1-10B-A1.8B-q4_K_M.gguf -p 512 -n 32 -t 8 -r 4
python -m bench run --suites answers --model models/GigaChat3.1-10B-A1.8B-q4_K_M.gguf --chat-format ""
```

Note: `AutoTokenizer.from_pretrained('ai-sage/GigaChat3.1-10B-A1.8B')` fails under
transformers 5.13 (`StrictDataclassFieldValidationError` on `routed_scaling_factor` in the
DeepSeek2 config). Load `tokenizer.json` directly with `tokenizers.Tokenizer.from_file`, or use
the GGUF's own tokenizer via `llama_cpp.Llama(..., vocab_only=True)`.
