# 2026-07-30 — corrections to the MoE result, and a measurement-hygiene lesson

Autonomous scouting round. Same box: i7-1165G7 (4c/8t, AVX512F/VNNI), 16.77 GB, GPU-less.
Engine: official `llama-b10176-bin-win-cpu-x64`, AVX-512 dispatch, `-t 8`.

This round's main output is **three corrections to yesterday's MoE write-up**, one of which
reverses the deployment recommendation. Corrections come first because they were already
reported as findings.

---

## Correction 1 — the speed comparison mixed cache states

Yesterday's MoE-vs-7B table was measured by benchmarking three models back to back. The 7B
(4.36 GiB) was resident in page cache from earlier runs; the MoE (6.02 GiB) was being read cold
from NVMe *during* its own benchmark. Decode reads ~1.1 GB of active experts per token, so
cold-vs-warm is not a rounding error on that path.

Re-measured so each model is warm **immediately after its own discarded warm-up run**, both under
the same ~28 % external load, back to back:

| model | prefill pp512 | decode tg32 |
|---|---|---|
| Qwen2.5-7B (warm) | 28.91 ± 1.06 | 7.35 ± 0.55 |
| **GigaChat3.1 MoE (warm)** | **59.16 ± 1.83** | **19.20 ± 5.16** |
| ratio | **+105 %** | **+161 %** |

So the MoE advantage was **understated** yesterday (+93 %/+105 %). The direction never changed,
which is why the conclusion stands, but the number reported was wrong.

**The decode figure is not stable.** Across five runs of the identical model and flags today:
13.49, 15.04, 19.20, 26.53 tok/s — a **2× spread**. Cause: 6.02 GiB of weights sits at this box's
RAM envelope. During one run `available` fell to **0.37 GB of 16.77** (the 7B's pages still
cached, plus the MoE, plus an editor), which is precisely the swap-adjacent regime this project
documented as F3. Pessimistic floor for the comparison (MoE worst 14.04 vs 7B best 7.90) is still
**+78 %**, so the ranking is robust even though the magnitude is not.

**Honest reading:** the MoE is roughly 2× on prefill and somewhere between 1.8× and 2.6× on
decode, and on a RAM-tight box its decode rate is *unstable*, not merely uncertain.

## Correction 2 — MLA does NOT give this model a cheaper KV cache

Yesterday's write-up sold MLA as "small KV, so long context is cheap". Measured against the
actual profile arithmetic:

| model | KV per 1 000 tokens |
|---|---|
| Qwen2.5-7B (GQA, 4 KV heads × 128) | 57.3 MB |
| GigaChat3.1 (MLA, 1 × 1 088 latent) | **56.6 MB** |

A **1.4 % difference**. MLA is cheap *relative to what 32 per-head caches would cost* — that part
of yesterday's note is true and is why the earlier test
`test_mla_kv_is_far_cheaper_than_per_head_attention_would_be` passes — but the model spends the
saving on a larger per-layer latent, so against a GQA-4 baseline there is nothing left. Its
long-context advantage is the **262 k trained window**, not a cheaper cache. Anything downstream
that assumed "MoE + MLA ⇒ long context is nearly free here" must be re-derived.

## Correction 3 — it does not fit the 8 GB production VM (this gates the recommendation)

Run through PR #3's `auto_budget()` (merged yesterday), which sizes `n_ctx` to the detected box:

| model | weights | 8 GB VM budget | room left for KV | n_ctx | verdict |
|---|---|---|---|---|---|
| Qwen2.5-7B | 4.70 GB | 6.50 GB | +1.30 GB | 22 528 | OK |
| **GigaChat3.1 MoE** | **6.47 GB** | 6.50 GB | **−0.47 GB** | 2 048 (floor) | **DOES NOT FIT** |

The weights alone consume the entire budget. `auto_budget` floors `n_ctx` at 2 048 and the
never-swap guard would refuse context — correct behaviour, and only visible because yesterday's
`dtype_bytes` fix made the KV arithmetic truthful.

Where it does fit:

| box | room for KV | auto n_ctx |
|---|---|---|
| 8 GB | −0.47 GB | — (refuses) |
| 12 GB | 3.23 GB | 56 832 |
| 16 GB | 6.63 GB | 116 736 |

**Revised recommendation:** GigaChat3.1 MoE is a ~2× win on the *dev-class* box and is **not
deployable on the current 8 GB production VM at all**. It becomes the obvious quality tier only
if that VM goes to **≥12 GB** — at Yandex Cloud's sourced $0.003129/GB-hour that is about
**+$9/month** for 4 GB, against roughly halving latency, which is a straightforward trade to put
to the customer. Until then the 7B stays. Yesterday's four gating conditions still apply on top.

---

## Scouted this round

| Candidate | Claim | Verdict |
|---|---|---|
| **llama.cpp `--load-mode`** (#20834, #26135, 23–27 Jul) | refactors mlock/mmap/directio into one flag: `none\|mmap\|mlock\|mmap+mlock\|dio` | **measured, PRELIMINARY — see below** |
| **MTP / NextN speculative decoding** (#25980, #26177) | free lossless decode speed-up for models shipping a draft head | **rejected for GigaChat**: the GGUF has no `nextn`/`mtp`/`eh_proj` tensors (414 tensors scanned). No compatible small draft exists for its tokenizer either, so `-md` is out too. |
| **WASTE** (`sqliteai/waste`, Apache-2.0, 29 Jul) | 2.78 T-param Kimi K3 on a laptop at 0.32 tok/s; experts as 3-bit RVQ streamed from NVMe, page cache **bypassed**, bounded LFRU cache | **not adoptable, one idea worth stealing** — see below |
| **TurboFieldfare** (29 Jul) | Gemma 4 26B in 2 GB RAM via SSD streaming + expert caching | same family as WASTE; unverified, no measurements read yet — backlog |
| **MiniMax-M3 MSA** (#24908, sparse attention in mainline) | MiniMax Sparse Attention merged into llama.cpp | note for the positioning file: sparse attention is now *mainline*, further eroding the custom sparse-KV track's novelty |
| `ggml-cpu`: tiled GEMM for BF16/FP16 (#26068) | CPU GEMM improvement | already inside b10176; no separate action |
| EAGLE3 / DFlash / DSpark speculative decoding | decode speed-ups | need draft heads/models this stack does not have; backlog with the blocker named |

### The one idea worth stealing from WASTE

Their measured cache cliff: an expert cache **smaller than one token's working set has a hit rate
of literally zero** (for K3, ~17 GB), and they therefore size budgets in whole multiples of the
working set. This project's own tiering code (`ramcrusher/kv_offload.py`,
`ramcrusher/gc_collector.py`) takes **fractional** budgets, and the RSS spike on 2026-07-07 was
already traced to a fractional budget behaving badly. The principle "a tier budget below one
step's working set is not a small cache, it is no cache" is a concrete design rule this project
should adopt and test. Filed as a backlog item.

### `--load-mode` — PRELIMINARY, do not adopt yet

Measured on the MoE, `-t 8 -r 3`, five modes back to back:

| load mode | prefill pp512 | decode tg32 |
|---|---|---|
| none | 67.55 ± 2.30 | 26.53 ± 0.91 |
| mmap (default) | 62.96 ± 1.29 | 22.35 ± 1.47 |
| mlock | 59.69 ± 1.36 | 23.39 ± 0.79 |
| mmap+mlock | 54.30 ± 6.40 | 19.53 ± 0.81 |
| dio | 60.90 ± 1.08 | 22.98 ± 0.69 |

**Not adopted, and the numbers should not be quoted.** The sweep started with **4.29 GB available
and 25.6 % external CPU load** — my own harness would mark it contaminated. All five cells ran
under similar conditions back to back, so the *ordering* (`none` fastest, `mmap+mlock` slowest) is
suggestive, but a flag that changes memory behaviour cannot be adopted from a run taken under
memory pressure. `none` also means 6 GB of anonymous committed RAM instead of file-backed pages,
which is exactly the wrong direction for the 8 GB VM. Needs a clean re-run with per-mode warm-up
and a commit-charge measurement, on an idle box.

---

## Measurement-hygiene lessons from this round

Two of my own tools failed, and both failures were silent:

1. **`pgrep` does not exist on this box.** Every "wait until the benchmark finishes" loop I wrote
   using it exited immediately, so I read partial logs and twice believed a run had finished when
   it was still going. Waiting on Windows needs
   `powershell -Command "(Get-Process llama-bench -EA SilentlyContinue | Measure-Object).Count"`.
   A wait that silently succeeds is worse than one that errors.
2. **`bench sweep` cannot drive this experiment.** It goes through `llama-cpp-python`, which has no
   `--load-mode` and is AVX2-only, so the flags that matter most on CPU are unreachable from the
   harness and had to be measured by hand. `bench` needs a native `llama-bench` backend — filed.

Neither is a code bug, which is why both slipped: the harness measured what it could reach, and
the wait loops "succeeded".

## Reproduce

```bash
# warm-vs-warm A/B (discard the first run per model)
for M in models/Qwen2.5-7B-Instruct-Q4_K_M.gguf models/GigaChat3.1-10B-A1.8B-q4_K_M.gguf; do
  llama-bench -m $M -p 512 -n 32 -t 8 -r 1     # warm-up, discard
  llama-bench -m $M -p 512 -n 32 -t 8 -r 3     # measured
done

python -c "from service.config import auto_budget; print(auto_budget(total_ram_bytes=8*10**9, model_key='gigachat3.1-10b-a1.8b'))"
python -c "
from gguf import GGUFReader
r=GGUFReader('models/GigaChat3.1-10B-A1.8B-q4_K_M.gguf')
print([t.name for t in r.tensors if 'nextn' in t.name or 'mtp' in t.name] or 'no MTP tensors')"
```
