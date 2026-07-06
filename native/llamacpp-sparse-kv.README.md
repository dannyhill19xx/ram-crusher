# In-graph query-aware sparse KV — llama.cpp patch

`llamacpp-sparse-kv.patch` adds RAM Crusher's **select-then-gather** attention as
an in-graph custom op to llama.cpp, so a real quantized model reads only the
query-critical KV pages at decode. It is the native realization of the mechanism
validated in PyTorch (`ramcrusher/sparse_attn.py`, `docs/real-model-sparse-kv.md`).

**Verified:** built from source on a GPU-less Windows box with `zig` (see
`build_llamacpp.sh`); on Qwen2.5-0.5B-Instruct-Q4_K_M the patched `llama-cli`
returns the **same needle answer as dense** while the attention attends only
**~10.7%** (k=.10) / **~24%** (k=.25) of KV positions.

## What it does

At a **clean decode step** — `n_tokens==1`, single stream, non-flash, no
MLA/sinks/softcap/attention-bias, F32 mask, **F32 query, F16/F32 KV**, non-ALiBi,
non-GROK, `head_dim==v_head_dim` — `build_attn_mha` routes attention through
`ggml_custom_4d(q, k, v, kq_mask)`. **Every other case (including a quantized KV
cache or an ALiBi model) falls back to dense** — verified: with `-ctk q8_0 -ctv q8_0`
the op does not fire and llama.cpp's dense path handles it. The op:
1. reads `kq_mask` to find the valid KV length,
2. computes each page's Quest criticality from per-page key min/max bounds,
3. selects the top-k pages + the attention-sink page + a recent window,
4. runs streaming-softmax attention over only those pages.

Enabled/tuned by env vars (dense when unset):
`RC_KV_TOPK=1 RC_KV_PAGE=32 RC_KV_KFRAC=0.25 RC_KV_RECENT=2 RC_KV_SINK=1 RC_KV_STATS=1`.

## Apply + build + run

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 72874f559c598b8f89fbb24864868337cf5afb4c      # base the patch was cut against
git apply /path/to/ram-crusher/native/llamacpp-sparse-kv.patch
# build with zig (no MSVC/cmake needed beyond pip): see ram-crusher/native/build_llamacpp.sh
ZIG=$(command -v zig) LLAMA_CPP=$PWD sh /path/to/ram-crusher/native/build_llamacpp.sh

RC_KV_TOPK=1 RC_KV_KFRAC=0.10 RC_KV_STATS=1 \
  ./build/bin/llama-cli -m qwen2.5-0.5b-instruct-q4_k_m.gguf -f niah.txt \
  -st --no-display-prompt --temp 0 -n 8 -fa off
# -> same answer as dense; stderr reports attention selectivity ~10.7%
```
`-fa off` forces the non-flash path the op hooks. Stats printed at exit:
```
attention selectivity   : 10.7% of KV positions attended (sel/dense) [MEASURED]
prototype total reads   : 60.7% of dense, incl. per-step bound recompute over all K [MEASURED]
PROJECTED (not measured): ~10.7% reads with O(1)/token maintained bounds + cold-page offload
```
Read these precisely: **10.7% is *selectivity*** (fraction of positions attended),
**not** bytes read. The prototype's actual traffic is **60.7% of dense** (a ~39%
reduction, from skipping cold-page V only; K is read *more* than dense because all
of it is rescanned for bounds each step). The **~10.7% reads** line is a
**projection**, not a measurement — it requires the two unbuilt pieces below.

## Honest scope (what this is and is NOT)

- **Correctness on a real model: shown for one case, not "accuracy preserved".**
  A single greedy NIAH decode (one needle/position, one 0.5B model, `-fa off`)
  reproduces the dense answer `91473` at k=.10 and k=.25. This shows the selection
  is *lossless for this case* — it is an anecdote (n=1), not a perplexity /
  multi-needle / sampling / multi-model result.
- **Not a wall-clock win yet.** The op is scalar C++ (per-element, with fp16→fp32
  conversion), so it is *slower* than ggml's SIMD dense path even reading fewer
  cells. The result is **algorithmic**: the attention only needs ~10–24% of KV
  positions to reproduce the model's output.
- **No net bandwidth saving yet.** Per-page bounds are recomputed from all K each
  step (→ 60.7% total reads). The real win needs bounds **maintained** O(1)/token
  (→ ~10.7%) and **cold pages offloaded** to NVMe (skip loading unselected pages).
  Those, plus a vectorized kernel, are the next increment
  (`docs/superpowers/specs/native-kv-offload.md`).
- Tested on one 0.5B model, single stream, greedy. Applies only to the clean
  decode case; all other paths fall back to dense automatically.
