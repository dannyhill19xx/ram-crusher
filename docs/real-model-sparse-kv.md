# Query-aware sparse KV on a REAL model — selection-quality verification

**What:** the native kvpages kernel (`native/ramcrusher_kv.dll`) driving a real
pretrained model's decode attention, to test whether the query-aware page
selection RAM Crusher's hot path depends on preserves a real model's output.

**Files:** [`ramcrusher/sparse_attn.py`](../ramcrusher/sparse_attn.py) (interception +
native-kernel routing), [`spike/real_model_sparse_kv.py`](../spike/real_model_sparse_kv.py)
(the experiment), [`tests/test_sparse_attn.py`](../tests/test_sparse_attn.py) (invariants).

---

## Why this, and not the llama.cpp port

The true v1 hot path is this selection running inside a llama.cpp/ggml attention
graph. That is **deferred effort, not a hard block**: it needs `cmake`
(pip-installable) plus a C++ toolchain not set up on this box (`zig c++` compiles
C++, and `llama-cpp-python` here is prebuilt DLLs with no vendored source). The
exact ggml hook points are known — `llm_graph_context::build_attn_mha`,
`ggml_soft_max_ext` / `ggml_flash_attn_ext`, and the `kq_mask` fill in
`set_input_kq_mask_impl` (`src/llama-graph.cpp`, `src/llama-kv-cache.cpp`): compute
per-page key min/max bounds → Quest top-k → additive −∞ mask on non-selected KV
before softmax.

So we ran the question we *can* verify here — does the **selection policy** keep a
real model's answers? — on a real model in PyTorch.

## Scope — quality only, NO systems claim

This prototype rebuilds the paged KV every decode step (`rc_kv_create` copies K/V
and scans all keys for the per-page bounds), so it touches **~100 % of the cache
and is slower than dense**. It measures selection *quality* on real learned
attention. It saves **no** RAM, bandwidth, or latency. The "KV selected %" is the
fraction an in-graph kernel *could* skip — not bytes this code skips.

## Method

- **Model:** Qwen2.5-0.5B-Instruct, real safetensors weights, `torch.float32`,
  `attn_implementation="eager"`, on a 16 GB GPU-less CPU box.
- **Interception:** reassign the module-global `eager_attention_forward`
  (transformers 5.13). At a decode step (`q_len==1`) the query is post-RoPE; the
  cached K/V are post-RoPE, pre-`repeat_kv` (GQA: 14 Q-heads over 2 KV-heads,
  head_dim 64). We route each Q-head's attention over its KV-head through the
  selected page set and return HF's expected shape `(B, q_len, num_heads, head_dim)`.
  Prefill (`q_len>1`) stays dense.
- **Scaling:** PagedKV/native attend over raw `q·k` then softmax; we pre-scale
  `q` by `1/√head_dim`, which leaves the top-k argsort unchanged (scaling>0) and
  makes the softmax match HF exactly.
- **Task:** ~1900-token needle-in-a-haystack with a **distractor** — the model must
  return the *vault* code `91473`, not the *archive* decoy `20386`.
- **Metrics:** needle recall under free greedy generation; and, teacher-forced on
  the dense model's own tokens, the sparse decode logits' **top-1 argmax
  agreement** and **KL(dense‖sparse)** vs full attention (the honest measures;
  logit cosine over a ~151 k vocab is lenient and shown only as a sanity check).
- **Configs:** `dense` (baseline) · `topk-pure` (no scaffold) · `StreamingLLM`
  (sink + recent, no query middle) · `Quest` (top-k + sink + 2 recent), at
  k = 10 % and 25 % of pages.

## Results (fresh clean-process run)

```
depth 0.15 (needle at sentence 19/132, outside sink & recent window)
  dense                                            ans '91473'
  quest(topk+sink+r2) k=.10  hit=True  top1=100%  KL=0.000  KVsel= 9.7%  kernel=True  '91473'
  quest(topk+sink+r2) k=.25  hit=True  top1=100%  KL=0.000  KVsel=24.7%  kernel=True  '91473'
  streamLLM(sink+rec) k=.25  hit=False top1= 33%  KL=1.962  KVsel=26.1%  kernel=True  '92583'
depth 0.85 (needle inside the recent window)
  quest k=.10/.25            hit=True  top1=100%  KL≈0                                 '91473'
  streamLLM k=.25            hit=True  top1=100%  KL=0.000                             '91473'
native==python parity on real-shaped tensors: True   (kernel=True on every sparse row)
```

**1. Query-aware selection reproduces the dense model's decisions.** Quest's
native-kernel sparse decode gives **100 % top-1 agreement and KL≈0** vs full
attention at both depths and recalls the correct code, selecting only 9.7–24.7 %
of KV pages. The instrumentation would expose a silent fallback (it would show
`kernel=False`, `KVsel≈100 %`, identical logits) and does not.

**2. Query-awareness is the mechanism — isolated at depth 0.15.** Where the needle
is provably outside the sink page and the recent window, budget-matched
StreamingLLM (~26 %, no query middle) diverges (top-1 33 %, KL 1.96) and returns a
wrong code `92583`, while Quest at equal budget stays exact. A local window can't
reach a distant needle; per-page criticality can. The control is uninformative at
depth 0.85 (needle inside the recent window). This reproduces the known result
that pure top-k needs the sink+recent scaffold.

**3. No distractor leakage** — no config emitted `20386`; this mainly reflects the
model's own disambiguation (dense does it too), not the selector.

## Honest limits

- **Quality only, no RAM/latency saved** (prototype re-reads 100 % of the cache).
- Single **0.5B** model, one needle / one distractor, **n=1 greedy** runs
  (deterministic, not a statistical accuracy rate).
- Fidelity is **teacher-forced** over ~10 decode steps atop a **dense** prefill.
- The systems thesis (memory/bandwidth on cheap CPU) is untested until the
  deferred in-graph ggml port exists.

## Adversarial verification

Before publishing, three independent agents (a) audited the metrics, (b) tried to
refute each claim, and (c) re-ran the experiment from a clean process.

- **Metric audit:** fidelity is honest apples-to-apples (teacher-forced, identical
  inputs, sparse decode vs unpatched dense; the earlier `scores[0]`-from-prefill
  bug is gone); KVsel% is correctly token-weighted; the top-k path genuinely calls
  the native DLL with no silent fallback; `dense` is a true passthrough.
- **Claim skeptic:** flagged that logit **cosine over a 151 k vocab is lenient** →
  we replaced it with **top-1 agreement + KL** (which came back 100 % / ≈0, a
  *stronger* result); flagged "reading 9.7 %" as a selection fraction, not bytes
  saved → scoped to quality-only; flagged "garbage"/"blocked" wording → corrected
  to `92583` (a wrong code, not the decoy) and "deferred effort."
- **Fresh reproduction:** confirmed Quest recalls at both depths, StreamingLLM
  fails at depth 0.15, kernel & parity True everywhere. No discrepancies.

## Reproduce

```bash
python -m pytest tests/test_sparse_attn.py -q     # invariants (parity, shape, passthrough)
PYTHONIOENCODING=utf-8 python -m spike.real_model_sparse_kv models/qwen2.5-0.5b-hf
```
