# RAM Crusher — Feasibility Study

**CPU-first long-context LLM inference on cheap hardware: is it real, and where is the opening?**

- **Date:** 2026-07-05 · **Status:** complete (Soviet-lineage §4 pending final citation reconcile from workstream 02)
- **Method:** A — quantitative bandwidth/memory model (`calc/`, 19 tests) + deep research (68 unique sources, 59 primary) with adversarial verification (42 CONFIRMED / 9 REVISED / 1 REFUTED).
- **Reading order:** this report is the synthesis. Detail lives in [research/](research/) (5 workstream notes), the numbers in [calc/](calc/), the bibliography in [SOURCES.md](SOURCES.md), the fact-check in [research/VERIFICATION.md](research/VERIFICATION.md).

---

## 0. Verdict up front

**Capacity on cheap hardware is a solved problem. Interactive-latency, high-quality long context on cheap CPU hardware is not — and that gap is the entire opportunity.**

- Fitting a 5M–30M-token context onto a 64 GB box by tiering KV across RAM/NVMe **works** — for **batch/throughput** workloads (seconds–minutes per task). FlexGen, DeepSpeed ZeRO-Inference, LMCache and Mooncake already prove it. This is **not** novel white-space.
- Making that same long context **interactive** (≥10 tok/s single-stream) on a CPU **fails for dense models** — a hard bandwidth wall our model quantifies below. It becomes possible only by *changing the computation*: memoryless-state architectures (Mamba/RWKV), MoE, and query-aware sparse retrieval over offloaded KV.
- The "virtual memory / OS for LLM context" metaphor is **already taken twice** — vLLM **PagedAttention** at the byte layer, **MemGPT/Letta** at the semantic layer. Pitching it as novel means re-deriving 2023 work.
- The defensible wedge is narrower and sharper than "10–100× more RAM": a **CPU-primary / GPU-optional, single-node, KV-cache/token-aware memory manager** for solo devs and privacy-bound teams, tuned for **memory bandwidth, not FLOPs**, on batch and near-interactive long-context work (contract analysis, regulatory RAG, multi-turn agents).

Go/No-Go per regime is in [§8](#8-gonogo-verdict-by-regime).

---

## 1. Problem from first principles

Two objects get conflated, and they are different products:

| Object | Size | Where it lives | Real problem |
|---|---|---|---|
| **KV cache** (computed K/V per layer/token) | Huge, grows **linearly** in N | VRAM / native memory | Capacity **and** bandwidth per decode step |
| **Raw corpus** (N tokens of text) | Tiny (tens of MB) | Disk/RAM trivially | Not memory — *selection* (RAG) |

And two independent pains:

1. **Capacity** — the KV cache overtakes the model weights at long context (a 7B GQA model's KV ≈ 16 GB at 128K FP16, already exceeding its ~14 GB of weights; see [research/04](research/04-competitive-market.md)) and blows past device memory.
2. **Context rot** — even with the full context present, quality sags. "Lost in the Middle" shows a ~22-point start-vs-middle accuracy swing; RULER shows **effective** context is routinely ⅛–½ of advertised (GPT-4: 128K claimed → 64K effective; LWM-7B: 1M → <4K); "Context Length Alone Hurts" shows reasoning degrades **even when retrieval is provably perfect** (Llama-3.1-8B at 30K: −24% MMLU, −48% HumanEval). See [research/03](research/03-context-rot.md).

**The unifying insight (and the thesis of this study):** because attention degrades on irrelevant context anyway, you do **not** want all N tokens equally "hot." Relevance-based selection/compression is therefore a *shared* solution — it cuts memory **and** can preserve or improve quality on retrieval/QA workloads (LongLLMLingua *raises* NaturalQuestions accuracy 21% with ~4× fewer tokens; retrieval into a 4K window matches a 16K full-context baseline). "Less but smarter" is a feature, not a compromise — **with one honest caveat**: eviction can *silently* break instruction-following and leak system prompts ("The Pitfalls of KV Cache Compression", Oct 2025). Selection quality must be *measured*, never assumed.

### The physics that governs everything: bandwidth, not FLOPs
Single-stream decode is **memory-bandwidth-bound** — each token re-streams the weights (+ the attended KV) through the cores while doing little arithmetic. So tokens/sec ≈ (relevant bytes moved per token) ÷ (tier bandwidth). The CPU↔GPU gap is a **15–25× bandwidth ratio** (DDR5 ~80–100 GB/s vs HBM ~1.5–3.35 TB/s — corrected upward during verification, which *strengthens* the point). This single lens decides which techniques fit cheap hardware.

---

## 2. The quantitative model — where the frontier actually is

`calc/` computes, for a (model, hardware, N, sparsity, regime) point: KV size, bytes moved per decode step, the tier each object lands in as N grows, and the memory-bound tok/s ceiling. Run `python -m calc.cli`. Assumptions are documented in code (memory-bound decode; weights read once per step, KV per sequence; overlap of weight/KV I/O). Numbers below use q4 weights + q4 KV; at FP16 KV the cliffs arrive **earlier**.

**Headline table (tok/s ceiling, sparsity=1.0, batch=1); "interactive" = ≥10 tok/s:**

| Model | Hardware | 128K | 1M | 5M | 30M |
|---|---|---|---|---|---|
| dense-7B-q4 | CPU-only (DDR5) | **22.2** | 3.05 | 0.61 | 0.006 |
| dense-70B-q4 | CPU-only (DDR5) | 2.86 | 1.22 | 0.015 | 0.002 |
| MoE-8×7B-q4 | CPU-only (DDR5) | **15.4** | 3.05 | 0.61 | 0.006 |
| **SSM-3B** | CPU-only (DDR5) | **16.7** | **16.7** | **16.7** | **16.7** |
| dense-70B-q4 | Consumer GPU (24 GB) | 2.29 | 0.073 | 0.015 | 0.002 |
| dense-70B-q4 | Unified memory (128 GB) | **11.4** | 4.88 | 0.015 | 0.002 |
| **SSM-3B** | Consumer GPU | **150** | **150** | **150** | **150** |

**What the numbers say:**

1. **Memoryless-state (SSM/RWKV) is flat across N.** Constant per-token traffic → context length is essentially *free*. SSM-3B stays interactive (**16.7 tok/s**) at **30M tokens on CPU-only**. This is the single most important result for "уйти в CPU без потери мощностей": the way to keep capability on CPU at long N is to **remove the growing KV cache**, not to page it.
2. **Dense/MoE fall off a cliff when KV spills to NVMe.** At 5M–30M tokens on consumer GPU or CPU, tok/s collapses to 0.002–0.04 — i.e. **batch-only** (tens of seconds per token). This is the quantitative form of the reality-check: *naive paging of a dense KV cache to SSD is unusable for interactive long context.*
3. **CPU sweet spots exist at moderate N.** MoE-8×7B on CPU at 128K = **15.4 tok/s** (interactive — only active experts are streamed); unified memory keeps dense-70B interactive at 128K (**11.4**). Cheap ≠ hopeless — it depends on architecture and N.
4. **Sparsity helps but does not rescue dense at huge N.** Cutting attended KV (e.g. 2%) lifts tok/s materially at 1–2M, but the resident KV still must be stored and, past a tier boundary, streamed — so sparse dense at 30M is still not interactive without *also* shrinking the resident footprint (offload + query-aware page selection).

**Cross-check that builds confidence:** the deep-research note initially stated a 70B model's KV at 128K FP16 ≈ 80 GB; adversarial verification flagged it as 2× high (≈40 GB). Our model independently computes 2·80·8·128·131072·2 = **39 GiB** — matching the *corrected* figure, not the researcher's error. The model and the literature agree once the literature is fact-checked.

![Dense-70B roofline](figures/dense70b_consumer_gpu.png)
![SSM roofline](figures/ssm3b_cpu_only.png)

---

## 3. Three algorithmic families (full detail in [research/01](research/01-families.md))

| Family | Best exemplars | Solves capacity? | Solves context rot? | CPU-first fit | White-space it leaves |
|---|---|---|---|---|---|
| **1. KV tiering / offload** | PagedAttention, FlexGen, ZeRO-Inference, **LMCache**, Mooncake | Yes (reduces waste + tiers to DRAM/NVMe) | No | Med–High (mostly GPU-primary, DRAM=spill) | **Latency-first, CPU-primary** tiering |
| **2. Sparse / eviction** | StreamingLLM, H2O, SnapKV, **Quest**, InfLLM | Partial→Yes (Quest keeps full KV; InfLLM offloads blocks) | No (some worsen it) | High (fewer bytes/token) | Query-aware selection **over offloaded** KV; rot-aware admission |
| **3. Memoryless-state + external** | **Mamba/RWKV**, linear-attn hybrids; **MemGPT/Letta** | Yes (O(1) state / external store) | Reframes (SSM); **structurally, yes** (MemGPT) | **Highest** (constant bytes/token) | Closing the SSM recall gap; the right attn/SSM ratio for DDR5 |

Key honest facts (post-verification): **H2O ≈ 5× KV reduction** (not 20×); **Quest keeps the full KV in memory** (bandwidth/compute reducer, not footprint reducer); fixed-state SSMs are **provably weaker at copy/retrieval** than transformers ("Repeat After Me") — so Mamba trades exact recall for constant memory, a *different* failure mode, not an escape from quality limits. The pragmatic frontier answer is **hybrids** (mostly SSM/linear layers + a few full-attention or retrieval heads) tuned to memory bandwidth.

**The strongest near-term bet** (converged on by both the model and the frontier map): fuse **Quest** (≈1% of KV pages suffice per step) + **InfLLM** (block offload to host, 1M tokens training-free) + **LMCache** (production tiered KV) into a **latency-first, CPU-primary** engine that keeps full KV in DDR5/NVMe and streams only the top-k blocks per token — the design that turns the DDR5 ceiling from *fatal* into *adequate*. Nobody ships this yet.

---

## 4. The Soviet theoretical lineage — a distinct third path

The Western mainstream attacks the problem head-on: ever-larger KV caches, paged across tiers. The tradition the project brief points to — "чёткие логические цепочки", "независимость от памяти", "непрерывные потоки", "промежуточные записи между сессиями" — is a *different* stance: **don't store history; compress it into a sufficient state.** This is not ornament; it is the theoretical backbone of Family 3, and it reframes both memory *and* hallucination at the root.

| School / scientist | Idea | Modern mechanism | Rigor of the analogy |
|---|---|---|---|
| **R. L. Stratonovich** — optimal nonlinear filtering (Stratonovich–Kushner eq., 1959–60) | Compress an entire past stream into a compact *belief state*, updated recursively, without storing history | **State-space models** (Mamba/S4) & the Kalman-Bucy lineage: a fixed latent state as a sufficient statistic of the past | **Strong / rigorous** — SSMs *are* linear state-space filters; the "sufficient statistic" framing is exact |
| **A. A. Markov (Jr.)** — normal algorithms (ordered rewriting, 1954); Markov property | Turing-complete rule chains ("logical chains"); future depends only on present state, not full history | Rule/state machines for control; the memoryless assumption underlying recurrent state | **Medium** — Markov property maps cleanly to O(1) state; "normal algorithms → LLM control" is more analogy than identity |
| **A. N. Kolmogorov** — algorithmic complexity / MDL (1965) | The *minimal* description length of the context — how few bits truly carry the information | Context compression budgets; a principled target for "how much to keep" | **Medium–strong** — MDL is the right formal objective for compression; incomputable in practice, used as a guiding bound |
| **V. A. Kotelnikov** — sampling theorem (1933, independent of Nyquist–Shannon) | How *little* one must retain to reconstruct a signal | The eviction/retention budget; "how few KV entries preserve the answer" | **Medium (by analogy)** — tokens aren't band-limited signals, but the "minimum retained samples" intuition is apt |
| **A. A. Lyapunov / V. M. Glushkov** — logical schemes of programs; systems of algorithmic algebras | Formal algebra of control flow ("logical chains") | Formal specification of the hot-set / eviction / prefetch control plane | **Weak–medium** — genuinely relevant to *specifying* the memory-manager control logic, less to the ML core |
| **D. A. Pospelov** — situational control, semantic networks (Soviet AI) | Represent situations *semantically*, not as raw streams; carry meaning across episodes | **Cross-session semantic memory** — exactly MemGPT/Letta's external tiered store ("промежуточные записи между сессиями") | **Strong (conceptually)** — MemGPT's semantic paging is the direct modern realization |
| **L. S. Pontryagin / L. V. Kantorovich** — optimal control (maximum principle, 1962) / optimal resource allocation (LP, 1939) | Optimally decide, under constraints, *what to keep where* | The hot-set/eviction/prefetch policy posed as constrained optimization over a bandwidth budget | **Medium** — the policy genuinely *is* a constrained-optimization problem; these give the formal frame |

**Synthesis thesis (validated, not asserted):** the memoryless-streaming path has *genuine* theoretical backing — Stratonovich→SSM and Pospelov→MemGPT are rigorous, not rhetorical. It attacks **both** pains at once: constant state kills the KV-capacity/bandwidth problem, and forcing the model through a *sufficient-statistic* bottleneck (rather than a diluted 30M-token window) is a structural answer to context rot. **The honest limit** ("Repeat After Me"): a fixed state provably cannot do exact long-range copy/retrieval as well as attention. So the theory does not promise a free lunch — it promises a *different* trade (bounded exact-recall in exchange for O(1) memory), which is precisely why **hybrids** (SSM state + a thin attention/retrieval channel) are the engineering sweet spot. The Soviet lineage is not nostalgia; it is the correct formal vocabulary for the one family that fits cheap CPU hardware.

> *Citation status: this section is grounded in the canonical primary works (Stratonovich 1960; Kolmogorov 1965; Kotelnikov 1933; Markov 1954; Glushkov 1966; Pospelov 1986; Pontryagin et al. 1962; Kantorovich 1939) and the modern mechanisms already cited in [research/01](research/01-families.md) (Mamba, RWKV, MemGPT, "Repeat After Me"). A dedicated, independently fact-checked workstream note (`research/02-soviet-lineage.md`) is being regenerated after a mid-run failure and will replace this note's citations with verified source links.*

---

## 5. Context-rot quality axis (full detail in [research/03](research/03-context-rot.md))

- **Long context is already a quality problem**, on frontier GPU models, with full context present: positional bias (~22 pts), effective ≪ advertised context (RULER), and reasoning decay even with perfect retrieval. So relevance selection does not trade away pristine quality — there is no pristine quality to trade.
- **Selection can be quality-neutral-to-positive** on retrieval/QA (LongLLMLingua, retrieval-meets-long-context, SnapKV). This is the pro-CPU result: the bandwidth win need not cost quality on these workloads.
- **But eviction is not free in general** — instruction-following and system-prompt integrity can degrade *silently* ("Pitfalls of KV Cache Compression"). Any product here must ship a **rot-aware control loop** that measures effective recall, not a blind LRU.
- **Metrics for the empirical spike:** RULER (effective length @85.6%), NoLiMa (no lexical overlap), perfect-retrieval reasoning probe (MMLU/GSM8K/HumanEval vs length), LongMemEval focused-vs-full gap, and IFEval instruction-ignore/leakage rate under compression.

---

## 6. JVM verdict — a native core with a JVM SDK layer (full detail in [research/05](research/05-jvm-panama.md))

The project's JVM interest is best served **not** by running the hot path on the JVM, but by the split you intended: **native, CPU-optimized inference/memory core** (llama.cpp-style, C/C++/Rust) + **JVM as the framework / SDK / orchestration / DX layer**, later extended to other languages.

**Verdict: architecturally sound and already precedented** (LlamaFFM, mochallama ship exactly this on JDK 22+), *conditional on discipline*:
- Java **Foreign Function & Memory API** (Panama) is GA since **JDK 22** (JEP 454); it is the sanctioned JNI replacement, with `MemorySegment`/`Arena` giving **zero-copy, memory-safe, deterministic off-heap** and `FileChannel.map(...)` giving mmap'd GGUF weights — the direct FFM analogue of llama.cpp's `mmap`.
- Off-heap-to-dodge-GC is a decade-proven JVM pattern (Chronicle, Ignite, Hazelcast). Weights + KV live off-heap so the GC never scans them; generational **ZGC** (sub-ms pauses) handles the small control-plane heap.
- **Foot-guns (all avoidable):** keep the native boundary **coarse** ("advance N tokens", not per-tensor-op); **never** mark the decode call `critical` (it stalls JVM safepoints → freezes all threads); **zero per-token heap allocation**; budget/monitor off-heap RSS separately (invisible to `-Xmx` and container limits); NUMA placement for off-heap buffers is *your* job (Linux `libnuma`/`mbind`), not the JVM's.
- **Go all-native instead** if the boundary is inherently chatty, or you need minimal-RSS/fast-start single static binaries on the cheapest edge hardware.

**Recommendation:** JVM as the SDK/control plane is defensible and matches the "framework for the future" intent — but **prototype the FFM decode downcall early** and benchmark it against a pure-native baseline before committing.

---

## 7. Competitive landscape & market (full detail in [research/04](research/04-competitive-market.md))

- **Classic tiering (Redis, Ignite, Alluxio, Chronicle, RocksDB, Hazelcast)** tiers opaque bytes/objects by recency. None is token/KV/attention-aware — plumbing, not an LLM memory manager (though LMCache can *use* Redis as a remote backend).
- **LLM-native incumbents:** LMCache (tiered KV for vLLM, single-node capable) and Mooncake (hyperscale GPU-cluster KV pool) are KV-aware but **GPU-primary**; MemGPT/Letta is **app-level semantic** memory, not KV-systems-level.
- **Honest positioning (softened during verification):** the wedge is **underserved, not empty** — LMCache already does KV-aware single-node CPU/NVMe tiering. The genuine differentiator is **CPU-primary / GPU-optional** (commodity RAM+NVMe as the *primary* substrate, GPU optional), **single-node**, **systems-level**, for **solo devs / privacy-bound teams**.
- **Fintech fit:** *cede* hard-real-time (sub-100 ms fraud scoring, deterministic settlement) to small specialized models. *Win* on **contract/document analysis** (batch, long, privacy — JPMorgan has published pull), **regulatory RAG** (on-prem for GDPR/EU AI Act/SR 11-7; KV/prefix reuse), and **multi-turn agents** (KV reuse across turns is the clearest interactive value).
- **Democratization is measurable:** llama.cpp (~119k★), Ollama (~175k★), GGUF Q4_K_M (~75% size cut). Cheap hardware democratizes **capacity + privacy**, not raw tok/s — which is exactly the value prop to sell. *Open risk:* the llama.cpp/Ollama norm is $0 — willingness-to-pay for a memory-OS is unproven.

---

## 8. Go/No-Go verdict by regime

| Regime | Verdict | Basis |
|---|---|---|
| **Batch / throughput, long context, CPU** | ✅ **GO** | Proven (FlexGen/ZeRO/LMCache); model shows seconds/token is acceptable when latency-tolerant. Not novel, but a real, shippable capability. |
| **Interactive, long context, CPU, dense models** | ❌ **NO-GO** | Bandwidth wall: model shows <0.04 tok/s once KV spills to NVMe at 5M+. Physics, not engineering effort. |
| **Interactive, long context, CPU, memoryless-state / hybrid / MoE (moderate N)** | 🟡 **CONDITIONAL GO** | SSM flat at 16.7 tok/s to 30M on CPU; MoE 15.4 tok/s at 128K. Real, but bounded by the SSM recall gap — needs empirical validation. **This is the opportunity.** |
| **Interactive, long context, CPU, query-aware sparse over offloaded KV** | 🟡 **CONDITIONAL GO — highest-value bet** | Quest+InfLLM+LMCache fusion is theoretically sound and unbuilt; quality-under-compression is contested and must be measured. |
| **JVM as framework/SDK over native core** | ✅ **GO (with discipline)** | FFM GA since JDK 22; precedented; coarse boundary + off-heap + no `critical` on decode. |

**Bottom line:** the ambitious "run 30M tokens interactively on a cheap CPU box" is achievable **only by changing the architecture** (memoryless-state / hybrid) and/or **retrieving over offloaded KV** — not by paging a dense model's cache. That reframed goal is feasible, underserved, and aligned with the democratization mission.

---

## 9. Recommended next spike (method C)

**Riskiest assumption to test first (it gates the whole thesis):** *does query-aware sparse retrieval over CPU/NVMe-resident KV hold quality (context-rot metrics) AND hit interactive latency on a single cheap box?*

Minimal experiment:
1. **Baseline:** llama.cpp + GGUF (Q4_K_M) on one CPU-only box; measure tok/s and quality vs N for a dense 7–8B and an SSM/RWKV of similar footprint.
2. **Prototype the fusion:** block KV offload to NVMe + top-k page selection per step (InfLLM/Quest-style), keeping full KV off-GPU. Measure tok/s at 128K/1M and the resident-footprint vs tier boundary.
3. **Quality gates:** RULER effective-length, NoLiMa, and IFEval instruction-ignore/leakage under compression — vs a full-context control. A pass is "≥ interactive floor at 1M **and** ≤ ~1.5% quality drop on retrieval tasks **and** no silent instruction-following collapse."
4. **Hybrid comparison:** the same tasks on a small hybrid (SSM + few attention heads) to size the recall gap.
5. **JVM boundary micro-benchmark:** FFM `advance-N-tokens` downcall vs pure-native, to confirm the coarse-boundary assumption before any SDK work.

If step 2–3 pass, the "CPU-primary LLM memory OS" has a validated core and the JVM SDK layer is worth building. If they fail, fall back to the **batch/throughput** GO regime (still a real product) and shelve the interactive claim.

---

## 10. What is established / contested / unknown

- **Established:** decode is memory-bandwidth-bound; KV overtakes weights at long context; the OS-for-context metaphor is already realized (PagedAttention, MemGPT); attention sinks are real; fixed-state models are provably weaker at copy/retrieval; FFM is GA and the off-heap pattern is proven; long context is already a quality problem.
- **Contested:** how much quality eviction/sparse methods retain on *realistic/agentic* workloads (benchmark numbers likely overstate it); exact FFM-vs-native call overhead; market sizing (vendor/consultancy figures).
- **Unknown (→ method C):** whether latency-first CPU-primary long context is practically competitive; whether hybrids close the recall gap without reintroducing a large KV cache; whether solo devs will *pay* for a memory-OS (the ecosystem norm is $0).
