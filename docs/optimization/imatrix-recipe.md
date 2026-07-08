# imatrix-calibrated Q4_K_M on Russian/club text (NOW-4)

Importance-matrix quantization is a **build-time-only** quality lever: **zero** runtime cost,
identical GGUF format/speed, but recovers ~10–30% of the Q4 perplexity gap (largest at low
bpw) — and calibrating on *representative Russian + club-domain* text focuses that recovery
where it matters for this deployment. Do it once per shipped model.

## Recipe (uses the llama.cpp tools already built this repo, `llama-imatrix`/`llama-quantize`)

```bash
# 0. Prepare a calibration corpus: a few hundred KB of representative RU + club text
#    (e.g. Department constitutions, event/post text exported from the public content).
#    Save as calib_ru.txt (plain UTF-8).

# 1. Compute the importance matrix from the F16/BF16 base GGUF.
llama-imatrix -m qwen-base-f16.gguf -f calib_ru.txt -o ru-club.imatrix -t 4

# 2. Quantize to Q4_K_M USING that imatrix.
llama-quantize --imatrix ru-club.imatrix qwen-base-f16.gguf qwen-ru-Q4_K_M.gguf Q4_K_M
```

Ship `qwen-ru-Q4_K_M.gguf` as `RAG_MODEL_PATH`. It runs at the exact same speed as a naive
Q4_K_M (same format), only with better Russian quality. Validate with `spike/atlanty_rag_eval.py`
plus a small Russian answer-quality check before/after.

**Note:** do NOT use I-quants (IQ4_XS) on mainline llama.cpp CPU — they decode slower there
despite being smaller; Q4_K_M is the CPU sweet spot (decode is bytes/token-bound).
Source: arXiv:2601.14277 (llama.cpp quant eval, Jan 2026).
