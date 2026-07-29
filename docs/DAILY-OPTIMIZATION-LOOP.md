# Daily Optimization Loop — protocol

**Purpose:** every day, turn the day's published work into at most one or two *measured* changes
to this project, and refuse to ship anything that isn't measured. Goal state: the fastest and
best-quality long-context RU RAG stack that runs on cheap, GPU-less hardware.

**Runs:** 14:03 local (Ekaterinburg, UTC+5) = **12:03 MSK**, daily.
**Owner:** autonomous agent. **Log:** `docs/optimization/daily/YYYY-MM-DD.md`.

The loop is deliberately small. One measured improvement a day compounds; a big unmeasured
refactor a day is how a codebase acquires numbers nobody trusts. The project already has the
right instinct here — prompt-lookup decoding was adopted, *measured slower on CPU*, and turned
off — and this protocol is that instinct written down.

---

## Step 0 — Guard (never skip)

```bash
git status --porcelain          # must be clean, or stash first
git checkout -b opt/YYYY-MM-DD  # NEVER work on master
```

Hard boundaries for the autonomous run:

| Never | Why |
|---|---|
| Commit or push to `master` | every change must be reviewable as a branch |
| Report a number that wasn't produced by a command in this run | the whole value of the loop is that its numbers are real |
| Gate on a run marked `contaminated` | see Step 1; a busy laptop lies by up to 45% |
| Install system-wide software (compilers, toolchains, drivers) without asking | side effects outlive the experiment |
| Download model weights > 5 GB without asking | disk and bandwidth are the user's |
| Delete or rewrite existing measurement records | the record is the asset |

Allowed without asking: `pip install` into the project env, downloading release binaries and
GGUFs under ~5 GB, creating branches/commits, writing under `spike/`, `bench/`, `docs/`.

## Step 1 — Baseline before touching anything

```bash
python -m bench run --suites retrieval --repeats 3
# with a GGUF present, also:
python -m bench run --suites retrieval,gen --model models/<model>.gguf --repeats 2
```

Read the verdict. If it is already `REGRESSED`/`FAILED` **before** any change today, that is
today's finding — investigate the drift instead of stacking a new experiment on top of it.

If the record says `contaminated: true`, the box was busy: re-run, or stop. A contaminated
number is worse than no number, because it looks like a number.

## Step 2 — Scout (bounded, ~15 min of tool calls)

Fixed source list, last 24–48 h only. `WebSearch` has been unreliable in this harness
(`effort` conflict) — `WebFetch` against these endpoints works:

| Source | URL |
|---|---|
| HN, by date | `https://hn.algolia.com/api/v1/search_by_date?query=<q>&tags=story&numericFilters=created_at_i>UNIX` |
| HN, by relevance + date floor | `https://hn.algolia.com/api/v1/search?query=<q>&tags=story&numericFilters=created_at_i>UNIX` |
| HF trending papers | `https://huggingface.co/papers` |
| llama.cpp releases | `gh release list --repo ggml-org/llama.cpp --limit 20` |
| llama.cpp merged PRs | `gh pr list --repo ggml-org/llama.cpp --state merged --limit 30 --search "CPU OR SIMD OR quant"` |
| ik_llama.cpp | `https://github.com/ikawrakow/ik_llama.cpp/commits/main` |
| arXiv new | `https://arxiv.org/list/cs.CL/recent`, `https://arxiv.org/list/cs.LG/recent` |

Queries that have paid off: `CPU inference`, `MoE offload`, `KV cache`, `quantization`,
`local LLM`, `prefill`, `reranker`, `embedding quantization`, `Russian LLM`.

For each candidate record: what it claims, **on what hardware**, whether the claim is prefill
or decode or memory, license, and whether it needs a GPU. Discard anything GPU-only — this
project's constraint is a GPU-less commodity box.

## Step 3 — Score and pick ONE (or two)

Score = (expected gain on *this* box × confidence) ÷ effort, with hard filters:

- **CPU-only?** If it needs CUDA/Metal/an NPU, it is not a candidate.
- **Measurable today?** If validating it needs hardware or downloads we don't have, file it in
  the log's *Deferred* section with what it would need. Do not half-implement it.
- **Which cost does it touch?** Name it: prefill (→ TTFT), decode (→ answer speed), RAM
  (→ capacity/no-swap), retrieval quality (→ recall/MRR), or index time. A change that improves
  none of these measurably is not an optimization, it is a preference.
- **Lossless or lossy?** Lossy changes must pass the quality gate, not just the speed one.

## Step 4 — Experiment

Write the experiment under `spike/` (one file, runnable, prints its numbers) or extend
`bench/` if it is a permanent metric. Then:

```bash
python -m bench run --suites <affected> --model <model> --repeats 3
python -m bench compare
```

For engine knobs, prefer the auto-tuner over guessing:

```bash
python -m bench sweep --model models/<model>.gguf --grid "threads=4,8 n_ubatch=128,512"
```

Isolate ONE variable per comparison. The AVX-512 result on 2026-07-29 is the template: the same
binary was run twice, differing only in which `ggml-cpu-*.dll` was reachable, so the +33 %
prefill could be attributed to the ISA and nothing else.

## Step 5 — Decide, honestly

| Verdict | Action |
|---|---|
| `IMPROVED`, no gate regression | adopt; commit with the numbers in the message |
| `UNCHANGED` | do **not** adopt; record the negative result |
| `REGRESSED` | revert; record why (this is a real finding about the box) |
| `FAILED` (quality gate) | revert unconditionally — speed never buys recall here |

Negative results get the same write-up as positive ones. Most days will be negative; that is
what a measured loop looks like, and it is what stops the same idea from being re-tried monthly.

## Step 6 — Log and report

Append `docs/optimization/daily/YYYY-MM-DD.md`:

```markdown
# YYYY-MM-DD
## Baseline        <verdict + the numbers, or "contaminated, skipped">
## Scouted         <candidate | claim | hardware | verdict: adopted/deferred/rejected + why>
## Experiment      <what was changed, the command, the before/after table>
## Decision        <adopted/reverted + the gate verdict>
## Deferred        <candidate + exactly what it needs to become testable>
```

Then commit on the branch and report: what got faster, by how much, measured how, and what was
rejected. If nothing improved, say so plainly — a day with an honest negative result is a
successful run of this loop.

---

## Standing backlog (highest value first, as of 2026-07-29)

These are scored, CPU-only, and blocked only on effort or a resource — check them before
scouting for something new.

1. **Ship the AVX-512 engine.** Measured +33 % prefill / −4 % decode on this box
   (`docs/optimization/2026-07-29-avx512-and-budget.md`). The official
   `llama-b*-bin-win-cpu-x64.zip` auto-dispatches to `ggml-cpu-icelake.dll`; `service/` already
   supports `RAG_LLM_BACKEND=llama-server`. Remaining work: pin the binary in `deploy/`, and
   re-measure on the **Zen4 production VM** (`ggml-cpu-zen4.dll`), where the gain should be
   larger (AVX-512 + VNNI + BF16, no client-frequency penalty).
2. **`threads=8` (SMT) instead of `4`.** Measured +11–16 % prefill and +8–13 % decode. The
   "physical cores only" rule of thumb is wrong on this box. Re-sweep on the 4-vCPU VM before
   changing the default there — a vCPU is not a core.
3. ~~**MoE for CPU decode.**~~ **DONE 2026-07-29** — GigaChat3.1-10B-A1.8B (MIT) measured +93 %
   prefill / +105 % decode over the dense 7 B, plus 35 % fewer tokens per Russian word
   ([2026-07-29-moe-gigachat.md](optimization/2026-07-29-moe-gigachat.md)). Profile added; the
   default is **not** flipped yet. Remaining work, in order: (a) widen the RU golden set to ≥30
   questions incl. abstain / multi-fact / long legal documents, (b) end-to-end TTFT A/B on a real
   corpus to confirm the derived ≈3×, (c) re-measure on the Zen4 4-vCPU VM where 6.02 GiB of
   weights against `RAG_RAM_BUDGET_GB=8` leaves much less headroom than the 7 B's 4.36 GiB,
   (d) customer sign-off on the terser answer style. Qwen3-30B-A3B stays out of scope: ~18 GB
   Q4 does not fit this box's RAM.
4. **HotPin expert pinning** (`github.com/LozzKappa/hotpin-llm`, 4 diffs on llama.cpp): `mlock`
   the hot experts, cold ones stay on NVMe; +45 % tok/s when the model exceeds RAM, bit-identical
   output. This is *this project's own thesis* (never swap, move fewer bytes) applied to the
   weights tier instead of the KV tier — they compose. The MoE model it needs now exists locally
   (item 3); still blocked on a C++ toolchain (none on the box since zig was removed). Note the
   boundary condition: HotPin only helps when the model **exceeds** available RAM, and GigaChat's
   6.02 GiB does not on a 16.8 GB box — so this becomes relevant for the 4-vCPU/8 GB VM, or for a
   larger MoE, not for the dev box.
5. **Binary/asymmetric embedding quantization for retrieval.** int8 queries × 1-bit documents:
   32× smaller document vectors, NDCG@10 −0.6 % , ~3.8× faster scoring
   (mixedbread, 2026-06-29). Directly applicable to `EmbeddingRetriever`; helps index RAM on the
   swap-0 box. Measure on the golden set — small n, so watch the gate.
6. **Re-check the chunk-size / budget relationship.** With truthful token accounting,
   `chunk_tokens=256` *words* ≈ 586 RU tokens — larger than a 448-token budget, so exactly one
   clipped chunk ever fits. Sweep `chunk_tokens` against recall@3 to find the size that lets
   3–5 chunks fit a real budget.
7. **imatrix-calibrated Q4_K_M on Russian** (`docs/optimization/imatrix-recipe.md`): free at
   runtime, recovers part of the Q4 quality gap. Needs `llama-imatrix` (present in the
   downloaded release zip) + a RU calibration corpus.
8. **OpenVINO backend** (`llama-b*-bin-win-openvino-*.zip`): would let the Iris Xe iGPU on this
   box carry prefill. Preview quality, no published numbers — an experiment, not a plan.

9. **Give `bench` a native `llama-bench` backend.** Found on 2026-07-30: the harness drives
   `llama-cpp-python`, which is AVX2-only and has no `--load-mode`, so the CPU flags that matter
   most are unreachable from `bench sweep` and had to be measured by hand. Until this exists, the
   harness systematically cannot measure the engine's best configuration.
10. **Clean re-run of the `--load-mode` sweep** (`none|mmap|mlock|mmap+mlock|dio`, new in
   llama.cpp #20834/#26135). Preliminary ordering suggests `none` > `mmap` > `dio` ≈ `mlock` >
   `mmap+mlock`, but the run was taken at 4.29 GB available / 25.6 % external load and must not be
   adopted. Needs: idle box, per-mode warm-up, and a **commit-charge** measurement — `none` trades
   file-backed pages for anonymous RAM, which is the wrong direction on an 8 GB VM.
11. **Adopt WASTE's working-set rule in the tiering code.** Measured by that project: an expert
   cache smaller than one token's working set has a hit rate of **zero**, so budgets should be whole
   multiples of the working set. `ramcrusher/kv_offload.py` and `gc_collector.py` accept
   *fractional* budgets, and the 2026-07-07 RSS spike was already traced to a fractional budget.
   Test whether a sub-working-set budget in our own code is likewise useless rather than merely small.
12. **Price the 12 GB VM upgrade to the customer.** The MoE needs ≥12 GB (it does not fit 8 GB at
   all); +4 GB is roughly +$9/month at the sourced Yandex Cloud rate, against roughly halving
   latency. This is a commercial decision, not an engineering one — surface it, don't decide it.

## Deferred, with the blocker named

- **AVX-512 `llama-cpp-python` wheel** — needs a C++ toolchain. The `llama-server` backend
  sidesteps it entirely, so this is optional.
- **ik_llama.cpp** (rewritten CPU GEMM, trellis IQ quants) — source-only, same toolchain blocker.
- **FairyFuse ternary AVX-512 kernels** (arXiv 2604.20913, 1.24× over Q4_K_M end-to-end on a
  Xeon) — needs ternary-trained weights (Fairy2i family); no RU model in that family yet.
