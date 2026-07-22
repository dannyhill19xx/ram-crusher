# RAM Crusher — Honest Positioning & Focus (2026-07-10)

Three honest gaps were raised against the project's thesis. This document closes them with a
measured experiment + a skeptical prior-art review (workflow `ramcrusher-priorart-wedge`, 4
web-research scouts + 1 adversarial judge). The conclusion is deliberately unflattering — that
is the point.

---

## Gap 1 — Is the "systems win" real? → **Capacity half MEASURED; interactive-at->RAM still open**

**What we measured NOW** (`spike/over_ram_kv.py`, this box: 16.8 GB RAM, swap-relevant):

| metric | value |
|---|---|
| logical KV served | **21.0 GB** (> physical 16.8 GB → a KV that *cannot* fit in RAM) |
| peak process RSS | **1.04 GB** (bounded to the 1 GB budget) |
| resident pages at end | 238 / 4996 = **4.8 %** |
| evictions / recalls | 14 971 / 10 213 (real query-aware offload traffic) |

A KV **larger than physical RAM was served with the working set held at the budget** — a
resident-all (dense) baseline is *physically impossible* here (OOM on a swap-0 box). This is the
first time the residency property was shown at **true >physical-RAM** (prior spikes ran 1–3 GB
< RAM and only showed page-cache boundedness).

**REAL-MODEL follow-up (2026-07-10, `spike/over_ram_real_model.py` + `over_ram_ceiling.py`):**
the capacity mechanism now also holds on a **real Qwen2.5-3B**, measured by *commit charge*
(PrivateUsage — the bytes that must be RAM-backed on swap=0; file-mapped pages are not):

| config (`-c 32768`, real needle) | peak commit | needle | decode |
|---|---|---|---|
| DENSE (KV in committed RAM) | **3.95 GB** | ✓ 91473 | 10.1 t/s |
| DISK-BACKED KV (`RC_KV_DISK`, file-mapped) + sparse+evict | **2.76 GB** | ✓ 91473 | 2.6 t/s |

The 1.19 GB gap = the KV, kept **off the commit charge** (physically on NVMe). And the "break",
**demonstrated**: under a **3.4 GB Win32 Job-Object commit ceiling**, **DENSE is OOM-killed**
(exit `0xC0000005`, no answer) while **DISK-BACKED survives and serves the needle**. Same model,
same context, same ceiling → dense dies, disk-backed lives. Surviving the ceiling means the
file-backed working set was forced under it by OS reclaim → the **RSS-under-pressure bound holds
too** (sidesteps the flaky Windows `VirtualUnlock`).

**What is STILL open (honest):**
- The one **unwon** piece is *interactive latency*: disk-backed decode was **2.6 t/s** (vs dense
  10.1) — it *survives*, but slowly. "Interactive AND cheap at >RAM" is not proven; the cost is the
  **scalar/single-thread kernel + disk faulting** (a SIMD-multithreaded kernel + smarter prefetch,
  or accepting batch/async, is the path).
- A *true >physical-RAM* real run (not a ceiling below physical) still needs feasible prefill; CPU
  O(n²) prefill of >100k tokens ≈ hours (needs a GPU/Linux box). The commit-ceiling is a faithful
  proxy for the swap=0 OOM condition.
- Selection **quality** validated separately at small scale on real Qwen (SPIKE 9/11); the synthetic
  21 GB run + these real-model runs together isolate the systems claim.
- **Verdict:** capacity + no-OOM-survival + correctness are now **demonstrated on a real model at a
  RAM ceiling**; only the *interactive-latency* half of "interactive-and-cheap-at->RAM" remains
  unwon (scalar kernel). That is exactly why native-KV is rescoped as a **fast-follower engine**, not
  novel research (Gap 3).

---

## Gap 2 — Is any of it novel? → **No systems-research wedge. (Closed, humbling.)**

Skeptical positioning of each headline claim against 2024–2026 prior art:

| RAM Crusher claim | verdict | who already did it |
|---|---|---|
| Query-aware sparse KV / page selection | **solved-by-prior-art** | **Quest** (ICML'24) — the exact per-page min/max→top-k, verbatim; **InfLLM** (NeurIPS'24) added block select + CPU offload + eviction (1M ctx / 26 GB) |
| NVMe KV offload beyond RAM ("VM for the KV") | **solved-by-prior-art** | **KVSwap** (Nov'25), **KVDrive** (SIGMOD'26, GPU/DRAM/NVMe 3-tier), **LMCache** (vLLM), llama.cpp `--slot-save` |
| In-graph select-then-gather + query-aware prefetch | **solved-by-prior-art** | **InfiniGen** (OSDI'24) — speculative query-aware prefetch over offloaded KV |
| Reclaim-to-file, **never swap** (reversible) | **oversold** | **llama.cpp mmap** already reclaims clean pages to file (for weights); **AirLLM** streams 70B on 4 GB (canonical proof naive streaming ≠ interactive) |
| CPU-only + interactive + long-ctx KV >RAM | **partially-open** | nobody occupies the *exact* intersection — but **KVSwap misses it only by using a Jetson GPU, capping at 32K, and batch-throughput** |
| Capacity >RAM **interactively AND cheaply** | **oversold** | FlexGen / ZeRO-Inference / AirLLM are cheap-but-not-interactive; the pairing is precisely the unproven part |

**The decisive finding:** **KVSwap** (arXiv 2511.11907, U. Leeds, Nov 2025) independently
implements essentially the whole RAM Crusher architecture — full KV on disk beyond device RAM +
query-aware "grouped critical KV prediction" + a reuse buffer. So *"nobody owns this"* is false.
It differs from RAM Crusher only by: running on a **Jetson (has a GPU)**, capping at **32K** ctx,
targeting **batch-8 throughput** not single-user interactive, and predicting via **low-rank K**
(ShadowKV-style) rather than Quest min/max.

**Algorithmic novelty is ≈ zero:** the native op is Quest criticality + StreamingLLM's sink+recent
window, copied to a GGML/CPU backend (the repo README says so). The only *unpublished* nuances are
(a) fusing the gather **in-graph in GGML** and (b) **reversible** reclaim via `madvise`/`VirtualUnlock`
— engineering deltas, not a research contribution.

**The one narrowly-defensible technical claim:** *"the first GPU-free / accelerator-free,
commodity-x86 + commodity-NVMe implementation of query-aware sparse KV"* — and **only after** the
make-or-break measurement (Gap 1) exists. As *research* it is thin and implausible for one person
(you'd have to out-engineer a SIMD-multithreaded CPU engine **and** beat KVSwap's accuracy).

**The real moat is the PRODUCT/DATA, not systems research** — a competitor cannot clone it from an
arXiv paper: the **Russian long-context RAG vertical** (RU tokenizer fertility measured ~1.58×,
hybrid BM25+dense retrieval measured recall@3 0.75→1.00, public-content ETL with an ACL/privacy
gate, swappable inproc/llama-server/ollama backend, the whole service in `service/`).

**Measured against a generic baseline, not just internal ablation (`spike/atlanty_vs_naive_baseline_eval.py`,
2026-07-22):** the prior recall@3 numbers above compare RAM Crusher's own configs against each other
(BM25-only vs hybrid vs +reranker) — all of them still get the RU-specific chunk anchors and content
shaping. Isolating what the RU-specific tuning (contextual chunk anchors, RU-stemmed BM25, hybrid
BM25+dense, event/community intent routing) buys over what an out-of-the-box LangChain/LlamaIndex-style
default retriever would do on the SAME content and the SAME 10-query hard set: **naive recall@3 0.70 /
MRR 0.68 → sovereign 1.00 / 0.90**. Small n (10 queries, one corpus) — real, not a generalization claim;
it isolates the RU-tuning delta, not a claim about any specific competing framework's exact numbers
(no LangChain/LlamaIndex dependency was run here — "naive" is this project's own primitives with every
RU lever switched off, which is the fair generic-default comparison point).

**Independent validation, not just internal ablation (`spike/sberquad_retrieval_eval.py`,
2026-07-22):** every recall@3 number above is measured against content this project wrote itself
(the Atlanty-shaped corpus, real or synthetic). To check "is this just your own eval?", the same
recall@3/MRR methodology was run against **SberQuAD** (Sberbank/DeepPavlov's public Russian
reading-comprehension benchmark, arXiv:1912.09723) — a dataset nobody at this project authored,
fetched live from its HF dataset (`kuznetsoffandrey/sberquad`, validation split). Full split: **5,036
questions over 3,971 unique passages, recall@1 = 0.910, recall@3 = 0.961, MRR = 0.937, BM25-only**
(the shipped default). Cross-checked against RusBEIR's own independently-published BM25 baseline on
this exact dataset (Recall@10 = 96.47, arXiv:2504.12879) — our recall@3 lands in the same range,
which is itself a useful sanity check that this isn't a broken or cherry-picked measurement. Honest
caveats: retrieval-only (no generation/LLM evaluated here); SberQuAD's paragraphs are shorter and more
topically distinct than a typical customer's real corpus, so this measures the retriever's baseline
competence on a recognized public benchmark, not a claim that production recall matches these numbers
on every customer's content.

**Pushing past this ceiling — what actually moves the needle (2026-07-22 experiment pass, same
script + `--embed-model`/`--reranker-model` flags added):** recall@3 was already near-ceiling above,
so a stricter recall@1 (0.910, meaning ~9% of questions don't retrieve their own gold passage FIRST)
was added to have headroom to actually detect an improvement, then several real candidate fixes were
measured, not assumed:

- **Hybrid BM25+dense, current shipped embedder** (`paraphrase-multilingual-MiniLM-L12-v2`, n=500
  subset): recall@1 **0.856** vs BM25-only's **0.966** on the same subset — hybrid retrieval
  *measurably hurts* here. This reproduces `spike/atlanty_embedder_ab.py`'s tiny-scale (n=10) internal
  finding at real external scale (n=500) — strong confirmation, not a fluke.
- **Hybrid BM25+dense, `intfloat/multilingual-e5-large`** (RusBEIR's own reported top performer, same
  n=500 subset): recall@1 **0.964**, recall@3 **0.990**, MRR **0.978** — statistically tied with
  BM25-only (0.966/0.990/0.978), i.e. no measurable gain, at ~10x the RAM (2.24GB vs 0.22GB) and
  materially slower indexing.
- **Hybrid BM25+dense, `ai-forever/FRIDA`** (RU-native, FRED-T5-encoder-based — not a generic
  multilingual model retrofitted onto Russian like the two above; loaded via sentence-transformers,
  not fastembed, same n=500 subset, 2026-07-22 follow-up): recall@1 **0.964**, recall@3 **0.990**,
  MRR **0.979** — again statistically tied with BM25-only, indistinguishable from e5-large's numbers,
  at 3.29GB and ~5.5 minutes wall time for just 339 passages + 500 queries (slower than e5-large).
  **This was the one untested lever with real potential to differ (RU-specific pretraining, not just
  RU-language coverage) — it didn't. Three embedders (generic-small, generic-large, RU-native) now
  triangulate the same result: embedder choice is not where this benchmark's remaining gap lives.**
  **Verdict: for this class of RU factoid retrieval, no tested embedder beats plain BM25 by a
  measurable margin — the earlier "keep MiniLM, bigger embedders don't help" call holds up at 50x the
  scale and across three genuinely different embedding approaches.**
- **Cross-encoder reranking, two different findings that must not be conflated:**
  - *Large torch cross-encoders* (`BAAI/bge-reranker-v2-m3` — the model RusBEIR itself uses — and
    `tomaarsen/Qwen3-Reranker-0.6B-seq-cls`): **inconclusive on quality.** Both took 15-20+ minutes
    of CPU time for just 20-100 questions in this sandboxed dev environment (no GPU) and were
    stopped. An isolated diagnostic (checked CPU flags: AVX-512/VNNI/BF16 all present; PyTorch
    reports MKL+MKLDNN available) ruled out "missing hardware acceleration" — these are just
    large (500M-1B+ param) models doing full forward passes per candidate on CPU, a workload class
    a GPU-free box can't serve quickly regardless of vendor. No quality verdict for either.
  - *The shipped FlashRank default* (`ms-marco-MultiBERT-L-12`, ONNX INT8): **conclusive, and bad.**
    Full run on the n=500 subset: **recall@1 0.084, recall@3 0.276, MRR 0.267** — collapsed from
    BM25-only's 0.966/0.990/0.978. Along the way, an isolated diagnostic (scoring 6-10 *identical*
    copies of the same passage in one batched call) found the ONNX scoring is **batch-position
    sensitive** — identical text got scores from 0.001 to 0.998 purely from its position in the
    batch. That looked like the likely root cause and was fixed in `service/rerank.py` (score one
    passage per call instead of batching all candidates in one request — see that file's updated
    docstring). **The fix did NOT rescue quality**: re-run with the fixed, batch-artifact-free
    scoring gave recall@1 0.072 / recall@3 0.248 / MRR 0.258 — statistically the same collapse.
    **Conclusion: the batching bug was real and worth fixing (a corrupted score is wrong regardless
    of whether it's the dominant effect), but the actual driver is that this specific reranker model
    is genuinely poor at judging RU factoid relevance** — not a Russian-language-coverage gap (it
    scored the single obviously-relevant Paris/France pair confidently at ~0.997-0.998) but an
    inability to correctly discriminate among several plausible RU candidates, exactly the skill
    this task needs. This is now a scale-confirmed, quantified version of the existing internal
    finding ("FlashRank hurts Russian", previously measured as 1.00→0.67 on a 10-query set) — at
    n=500 external data the damage is worse (0.99→0.25), not better. **`RAG_RERANK` should stay off
    by default; this is not a "needs a bigger box" problem, it's a "this model doesn't work for RU"
    problem**, and the two untested large cross-encoders remain the only candidates that might
    actually help, contingent on solving their CPU latency first.
- **Where the remaining ~5-9% of misses actually come from** (manual review of 12 sampled top-1
  misses out of 114/2000 on a larger SberQuAD slice): the large majority are **same-source-document
  near-duplicates** — e.g. two different paragraphs of the same Wikipedia article on trolleybuses, or
  steam-engine improvements, competing on shared vocabulary, with the gold passage typically still
  ranked 2nd or 3rd (not absent). A minority are genuinely vague/short questions with little retrievable
  specificity. **Neither failure mode is fixed by a better embedder or reranker** — the former is a
  structural property of Wikipedia-style corpora built from multi-paragraph articles (much less common
  in a real customer's FAQ/knowledge-base corpus, where documents are usually topically self-contained),
  and the latter is closer to an inherent question-answerability limit than a retrieval defect.

**Reading:** the retrieval ceiling for this class of problem (RU factoid QA over a well-formed corpus)
looks like it's already close to being reached with plain BM25-only. Every lever tried so far — three
embedders (generic-small, generic-large, RU-native) and the shipped reranker — either ties BM25 or
actively makes it worse; none has beaten it. That makes BM25-only not "the untuned default" but the
**measured best option among everything tested**. The only two candidates left that could plausibly
still beat it (`bge-reranker-v2-m3`, `Qwen3-Reranker-0.6B`) remain untested on quality because their
CPU latency wasn't solvable in this sandbox — that, not another embedder or reranker swap, is the one
genuinely open follow-up: get either running fast enough (GPU, or an ONNX/quantized export) to actually
measure whether it fixes the "gold passage already in top-3, just not ranked first" failure mode found
in the miss analysis above, since that's the one gap BM25-only structurally can't close on its own.

**Cost/autonomy vs a cloud API, computed not asserted (`calc/cost_model.py`, 2026-07-22):** the design
doc's stated benefit of self-hosting is "no per-token cost, predictable fixed hardware cost" — true, but
"fixed" isn't automatically "cheaper"; it's cheaper only above a break-even query volume, which nobody
had computed. Real sourced inputs: Yandex Cloud compute ($0.008996/vCPU-hour, $0.003129/GB RAM-hour) →
a 4 vCPU/16 GB VM is **$62.82/month fixed**, vs Claude API's per-token marginal cost (Sonnet 5 $3/$15,
Haiku 4.5 $1/$5 per MTok). At a realistic short-answer query (~600 input / ~80 output tokens, matching
`RAG_CONTEXT_TOKENS=448` + the "1–3 sentences" system prompt), **break-even is ~21K queries/month vs
Sonnet 5, ~63K/month vs Haiku 4.5** — a business-club chatbot's realistic volume (dozens–low-hundreds/day)
sits well *below* that, further pushed down by the semantic answer cache absorbing repeat questions.
**Honest reading: at current realistic scale, self-hosting is not the cheaper option on pure compute
cost — the driver is data sovereignty (no third-party data exposure), not cost savings.** That's a real,
defensible reason (matches the RU-sovereignty positioning throughout this doc), just not the one the
design doc's phrasing implied. Cost parity only favors self-hosting at genuinely high volume, or with a
cheaper/faster model than the measured 6.75 tok/s 7B baseline (itself measured on the dev box, not yet
re-measured on the actual Zen4 production VM — an existing open item, see Gap 1's phase-0 latency note).

**Multi-tenant pooling widens who the break-even applies to (`calc/cost_model.py`
`pooled_breakeven_queries_per_month`/`max_tenants_within_capacity`, 2026-07-22):** the ~21K/month
break-even above assumes ONE tenant alone justifies the whole VM. Since `service/tenant.py` lets several
customers share one running sidecar (one model instance, isolated indexes), N tenants can split the same
$62.82/month fixed cost N ways — at N=4, each tenant's own break-even drops to **~5.2K queries/month**
(~175/day); at N=8, **~2.6K/month** (~85/day). This is arithmetic, not a new capacity: the pool's
*combined* break-even volume is unchanged (still ~21K/month total) — pooling doesn't create cheaper
compute, it lets several small customers, none of whom alone would justify self-hosting, jointly clear the
same bar. The binding constraint is the single-flight decode-bound capacity ceiling
(`self_hosted_capacity_queries_per_month`, ~222K queries/month at the measured 6.75 tok/s baseline) — at
these break-even volumes there's roughly 10x headroom before that ceiling matters, so it isn't the limiter
until well past N=10 tenants each running at their own break-even simultaneously. **Practical reading:**
the earlier "narrow break-even window" concern (single large client only) is less of a blocker than it
looked — the realistic go-to-market path is several small-to-mid customers on one shared VM, not one
customer alone clearing 21K/month.

---

## Gap 3 — Five projects for one person → **Focus. (Closed, decision.)**

**KEEP:**
1. **`service/` — the Russian RAG product.** The only cloneable-proof moat; what a customer pays
   for. This is the center of gravity now.
2. **`native/` KV core — RESCOPED as a fast-follower engine**, not novel research. Its job: serve
   the product cheaply on GPU-less CPU boxes, folding in KVSwap / InfiniGen / ik_llama.cpp ideas.
   **First and only gating deliverable:** the make-or-break *>RAM, real-model, interactive, no-swap
   vs dense* measurement. Until that exists, the systems thesis is unproven and the framing must
   stay "engineering to serve the product," not "new systems research."
   **New 2026-07-22 lead to fold in:** TurboQuant (Zandieh et al., ICLR 2026, arXiv:2504.19874) —
   online KV-cache vector quantization (Walsh-Hadamard rotation + Lloyd-Max codebook), reported
   3-4 bit/dim, ~4.6x K-cache compression at <10% quality/latency overhead, with existing CPU-only
   community ports for llama.cpp (unvalidated by us — not yet run against this project's own
   sparse-KV patch; a concrete candidate to compose with query-aware eviction rather than a
   replacement for it, since TurboQuant compresses per-entry size while sparse-KV reduces entry
   *count* — the two address different axes of the same budget).

**SHELVE** (code retained as record; stop investing):
- **`swarm/`** (consistent-hash ring, TLS, HMAC, DiLoCo, Sybil) — a solved, heavily-contested space,
  orthogonal to both the wedge and the RU product; pure scope sprawl with no single-box proof yet.
- **training** (LoRA / MeZO on CPU) — commodity capability, not a differentiator, not on the
  critical path; revisit only if the product demonstrates a concrete domain-adaptation need.
- **JVM / Panama SDK** — premature: binding an unvalidated scalar-kernel engine is polishing a
  foundation that may not hold. Collapse to a thin CLI/HTTP call into `service/`.

---

## What a true innovator does here

Stop selling novelty that isn't there. Own the wedge that is real — **a CPU-cheap engine serving a
Russian RAG product a competitor can't clone** — and do exactly one of two things:
1. Produce the single make-or-break measurement (real model, >RAM, interactive, no-swap, vs dense)
   that would justify the *one* narrow technical claim; **or**
2. Ship the product on a fast-follower engine (llama.cpp/KVSwap-style) and move on.

Everything else is motion, not progress.

**Sources:** Quest (arXiv 2406.10774), InfLLM (2402.04617), InfiniGen (OSDI'24, 2406.19707),
KVSwap (2511.11907), KVDrive (2605.18071), LServe (2502.14866), LMCache, Mooncake (2407.00079),
FlexGen (2303.06865), ZeRO-Inference, AirLLM, KTransformers, PowerInfer (2312.12456), MemGPT
(2310.08560), llama.cpp mmap. Full structured findings: workflow `ramcrusher-priorart-wedge` journal;
experiment: `spike/over_ram_kv.py`.
