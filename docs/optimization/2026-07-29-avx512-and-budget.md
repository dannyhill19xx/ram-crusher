# 2026-07-29 — AVX-512, thread count, and a budget that lied

Measured on the dev box: **Intel i7-1165G7** (Tiger Lake, 4 cores / 8 threads, AVX512F +
AVX512VNNI + AVX512VBMI, 12 MB L3), 16.8 GB RAM, GPU-less, Windows 11.
Model: `qwen2.5-3b-instruct-q4_k_m.gguf` (1.95 GiB, 3.40 B params).
Harness: `bench/` (this commit). Every number below came from a command; nothing is projected
unless labelled PROJECTED.

---

## 1. The dev box has AVX-512 and the build was not using it

`docs/optimization/2026-07-08-atlanty-speedup-plan.md` filed "native AVX-512 rebuild" as a
**client-VM** action, on the observation that "our installed `llama-cpp-python` reports AVX2=1
and no AVX512 — a generic wheel. On the client's Zen4 … a native rebuild is the single biggest
*free* prefill win."

The wheel observation was right. The inference drawn from it was wrong: the *dev box* is also
an AVX-512 machine. CPUID reports `avx512f avx512vnni avx512vbmi avx512bw avx512dq avx512vl
avx512ifma avx512vbmi2 avx512bitalg avx512vpopcntdq`, while `llama_cpp` 0.3.22 reports
`AVX2=1` with no AVX-512 at all. So **every local measurement in this project's history was
taken on a build ignoring the widest units the CPU has**, and the largest free lever was filed
as somebody else's box.

`bench/fingerprint.py` now records CPU *capability* (CPUID) separately from *usage* (llama.cpp
`system_info`) and every `bench run` prints the difference, so this class of miss cannot recur
silently.

## 2. AVX-512 measured: +33 % prefill, −4 % decode

Clean single-variable A/B. Same official binary (`llama-b10176-bin-win-cpu-x64`), same model,
same flags; the only difference is which `ggml-cpu-*.dll` variants were present, so runtime
dispatch picked `icelake` (AVX-512) in one directory and `haswell` (AVX2) in the other.

```bash
llama-bench.exe -m qwen2.5-3b-instruct-q4_k_m.gguf -p 512 -n 24 -t 4,8 -r 3
```

| threads | ISA | prefill pp512 t/s | decode tg24 t/s |
|---|---|---|---|
| 4 | AVX2 (haswell) | 44.06 ± 0.72 | 15.35 ± 0.03 |
| 4 | **AVX-512 (icelake)** | **58.87 ± 1.20**  (+33.6 %) | 14.78 ± 0.15  (−3.7 %) |
| 8 | AVX2 (haswell) | 51.09 ± 0.77 | 17.40 ± 0.40 |
| 8 | **AVX-512 (icelake)** | **65.16 ± 0.45**  (+27.5 %) | 15.92 ± 1.60  (−8.5 %) |

**AVX-512 helps prefill and slightly hurts decode.** That is not a paradox, it is the two
bottlenecks: prefill is arithmetic-bound, so wider int8 units (VNNI `vpdpbusd`) pay off;
decode is memory-bandwidth-bound, where width buys nothing and the AVX-512 frequency license
on Tiger Lake costs a few percent. The decode delta is consistent in direction across both
thread counts, though the `-t 8` sample's ±1.60 spread puts it near the noise floor.

For a RAG product this is an easy call: TTFT is the felt pain (seconds), decode is hidden
behind streaming, and prefill is what TTFT *is*.

## 3. SMT threads beat physical cores here (+11–16 % prefill, +8–13 % decode)

`service/config.py` defaults `threads=4` / `threads_batch=4` — physical cores — following the
usual "don't oversubscribe" rule and this project's own `spike/threads.py` finding that matmul
throughput collapses on oversubscription. Measured on this box, 8 threads wins on **both**
paths (table above). 8 logical threads on 4 cores is SMT, not oversubscription; the cliff
`spike/threads.py` found was at 16 threads on 8 logical cores.

Caveat before changing the production default: the target VM is **4 vCPU**, and a vCPU is
already a hyperthread. Re-run `bench sweep` there.

## 4. End-to-end through the real service path

Same question, same index, same 147-token prompt, `service/rag.py` → `service/llm.py`:

| backend | TTFT cold | total cold | TTFT warm | total warm |
|---|---|---|---|---|
| in-proc `llama-cpp-python` 0.3.22, AVX2, t=4 (current default) | 3.45 s | 5.35 s | 0.07 s | 2.20 s |
| `llama-server` b10176, AVX-512, t=8 | **2.14 s** (−38 %) | **3.62 s** (−32 %) | 0.07 s | 2.47 s |

Answers were identical and correct in Russian. Note the warm row: in-proc is *faster* there
(2.20 vs 2.47 s), which is exactly the AVX-512 decode penalty from §2 showing up in the felt
path — the two measurements corroborate each other.

**This comparison is not single-variable** (process boundary + ISA + thread count all differ);
§2 is the clean isolation. What it does establish: the win is reachable in production **with no
code change** — `service/` already supports `RAG_LLM_BACKEND=llama-server`, and the official
release zip needs no compiler (there is none on this box any more; `zig` was removed).

## 5. The retrieval budget was counted in the wrong unit

`service/rag.py` costed chunks with `_WORDS = len(s.split())` while the knob is named
`RAG_CONTEXT_TOKENS` (default 448). Measured on the club corpus with the Qwen2.5 tokenizer:
**138 words → 444 tokens = 3.22 tokens per word.** Russian on a non-RU-dense tokenizer is
token-expensive, so a budget labelled 448 tokens admitted ~1441 real tokens — and prefill, hence
TTFT, is linear in real tokens. The `config.py` note that "~448 balances TTFT vs faithfulness on
this box" was tuned against a mislabelled unit; the real operating point was ~1440.

### What the fix exposed: the defaults were mutually impossible

With honest accounting at the production chunk size (`chunk_tokens=256` *words*), one chunk is
**586 real tokens — larger than the entire 448-token budget**. `KnapsackPolicy` drops any item
that exceeds the budget, so truthful accounting produced an **empty context**, i.e. the model
abstaining ("нет информации") with the evidence sitting in the index. The word-count proxy had
been masking this by under-counting ~3×.

So the accounting fix needed a packing fix: a budget must **clip, not annihilate**. When nothing
fits, `retrieve_and_pack` now keeps the highest-scoring chunk truncated to the budget at a
word boundary (bisection over word count, so an exact tokenizer is called O(log n) times).

| unit | links kept | REAL context tokens | vs the stated 448 budget |
|---|---|---|---|
| `words` (previous behaviour) | 1 | 585 | **1.31×** over |
| `exact` (model tokenizer) | 1 | **447** | **1.00×** — on budget |
| `3.2` (calibrated ratio) | 1 | 319 | 0.71× (this legal text is 2.29 tok/word, so the RU constant over-charges) |

The budget now means what it says, which turns `RAG_CONTEXT_TOKENS` into direct, predictable
control over prefill. Exact counting costs a `vocab_only=True` GGUF load — **1.08 s, 89 MB RSS,
no weights read** — once at startup, and one tokenizer call per chunk for the life of the index.

`RAG_BUDGET_UNIT` selects `exact` (new default) | `words` (previous) | a float ratio. Losing the
tokenizer degrades to the measured RU ratio rather than silently reverting to words, because a
3× unit change behind the operator's back is worse than an approximation.

**Honest scope:** on the 10-query golden set the unit changes nothing measurable (recall@3 0.90
either way; the packed context is only ~172 tokens, far under any budget). This fix removes a
*latent* 3.2× overshoot that binds on real customer corpora — the legal appliance ingests
multi-page contracts, exactly where chunks are large — plus a real abstain-on-oversized-chunk
bug. It is not a measured 3× TTFT win today.

## 6. Also fixed: a cross-platform `ref_id` bug

`service/vault.py` built `ref_id` with `str(rel)`, emitting `raw\a.md` on Windows and
`raw/a.md` on Linux for the same note — so the same vault indexes under two different ids
depending on the host, breaking link dedup and cache keys. Now `rel.as_posix()`. This was the
one red test in the suite (CI runs Ubuntu, so it only failed locally).

---

## What was NOT established

- No claim that AVX-512 helps on the **Zen4 production VM** — different microarchitecture
  (`ggml-cpu-zen4.dll`, has BF16 that Tiger Lake lacks). Expected to be larger; unmeasured.
- The `-38 % TTFT` e2e number bundles three variables. Treat §2 as the finding, §4 as the
  demonstration that it is reachable.
- `threads=8` was measured on 8 logical CPUs, not on 4 vCPUs. Do not port the default blindly.
- Nothing here raises the model's *quality* ceiling. These are latency and accounting levers.

## Reproduce

```bash
python -m bench fingerprint                     # capability vs usage, incl. unused SIMD
python -m bench run --suites retrieval --repeats 3
python -m bench run --suites gen --model models/qwen2.5-3b-instruct-q4_k_m.gguf
python -m bench sweep --model models/qwen2.5-3b-instruct-q4_k_m.gguf --grid "threads=2,4,8"
```

Records land in `bench/results/`; `python -m bench compare` diffs the latest against the pinned
baseline and exits non-zero on a regression (2 = a quality gate fell).
