<!-- Generated from deep-research workflow. Adversarial verification: {'CONFIRMED': 9, 'REVISED': 5}. -->
# CPU-First Long-Context LLM Inference: Memory-Tiering Landscape, Fintech Fit, and the "LLM Memory OS" White-Space

*Feasibility note — July 2026. Confidence is flagged inline: **[established]** = load-bearing primary/official source; **[vendor-reported]** = single-vendor or blog figure, directional only; **[contested]** = sources diverge.*

## Thesis in one paragraph

Long-context LLM decode is **memory-bound**, not compute-bound: the KV cache grows linearly with context length and dominates the working set. That is exactly the regime where cheap, abundant CPU DRAM + NVMe (hundreds of GB to TBs per node) could substitute for scarce, expensive GPU HBM (an H100 has ~80 GB) — *if* something manages that tiered memory with awareness of what a KV cache actually is. The general-purpose tiering systems (Redis, Ignite, Alluxio, Chronicle, RocksDB, Hazelcast) tier **opaque bytes/objects/pages by recency** and are content-agnostic. The LLM-native incumbents (LMCache, Mooncake) *are* KV-aware but **GPU-first** — HBM is tier-0 and CPU/DRAM/SSD exist to keep the GPU fed. MemGPT/Letta manage memory at the **application/token layer**, not the KV-tensor layer. Nobody today ships a **CPU-first, KV-cache-native long-context memory manager** for llama.cpp-class local engines. That is the white-space.

---

## Part 1 — Competitive landscape of memory-tiering systems

### 1a. General-purpose tiering systems: capable, but content-agnostic

All six do some form of RAM↔SSD tiering, but the *unit* they tier is a byte, object, page, or record — never a token-indexed attention tensor. None understands that a cached block is reusable only when it shares an **exact token prefix and position** under a **specific model + quantization**, which is the defining property of an LLM KV cache.

| System | Tiering mechanism | Unit tiered | Placement policy | KV/token-aware? | Why it is *not* an LLM-context memory manager |
|---|---|---|---|---|---|
| **Redis (Enterprise "Auto Tiering", ex-"Redis on Flash")** | Hot keys/values in DRAM, warm values on NVMe/SATA SSD via Speedb engine; RAM:Flash ratio tunable live [1] | Key–value pair | Access-recency ("hot/warm") [1] | No | Tiers opaque values by recency; enterprise-only feature; no notion of prefix reuse or attention state. LMCache actually uses Redis merely as a *backend blob store* [7] |
| **Apache Ignite** | Off-heap "page memory" tier + native persistence (WAL + checkpointing) on disk as durable superset [2] | Fixed-size page / cache entry | Random-LRU page rotation (persistence on) or user eviction policy (off) [2] | No | Page-oriented, GC-avoidance design for OLTP/compute grids; disk holds a superset, RAM caches a subset — no token semantics [2] |
| **Alluxio (DORA)** | Decentralized page-level distributed cache between compute and object storage (S3) [3] | File / page (Parquet, model weights) | Consistent-hashing ring; I/O-pattern caching [3] | No (weights/data, not KV) | Accelerates **model-weight loading and training data** (reports ~90%+ GPU utilization, 10x model-load speedups for Inferless) — not runtime attention cache [3] |
| **Chronicle (Map / Queue / QBM)** | Off-heap, memory-mapped files shared across processes; disk-backed, GC-free [4] | Serialized record / map entry | Memory-mapped, OS page cache; sized to disk not RAM [4] | No | Ultra-low-latency IPC/persistence for trading (sub-40µs queue latency, ~40ns inter-process reads) [4]; a KV store, not an inference cache |
| **RocksDB** | LSM-tree: MemTable (RAM) → SST files (disk) across levels; block cache (LRU/Clock) for reads; optional compressed second-tier cache [5] | KV pair / data block | LRU/Clock block cache; leveled compaction [5] | No | Embedded storage engine; block cache tiers *disk blocks*, not attention tensors. Used *inside* other systems, not as a context manager [5] |
| **Hazelcast (Tiered Storage)** | HybridLog data structure spanning NATIVE off-heap memory + NVMe SSD; hot entries paged into memory [6] | IMap entry | LRU spill to disk; NVMe-only supported [6] | No | Commercial IMap extension; TTL/eviction unsupported on tiered maps [6]; object grid, not KV-cache-aware |

**Common failure mode:** every one of these tiers by *access recency of an opaque value*. An LLM KV cache's "hotness" is instead governed by **prompt-prefix reuse**, **model/quant identity**, and **positional validity** — semantics none of these systems model. They can *store* KV blobs (LMCache literally uses Redis/NVMe as cold tiers [7]) but cannot *manage* them intelligently.

### 1b. LLM-native incumbents: KV-aware, but GPU-first or app-layer

| System | Layer of operation | Tier-0 assumption | CPU-first? | Key reported numbers | Gap it leaves |
|---|---|---|---|---|---|
| **LMCache** | KV-tensor cache connector for vLLM; tiers **GPU HBM → CPU DRAM (pinned) → local disk/NVMe → remote (Redis/Mooncake/InfiniStore)** [7] | GPU HBM | No — CPU/DRAM/NVMe are spillover to feed the GPU | Reported up to ~15x throughput on multi-round QA/doc analysis **[vendor-reported]**; concrete disk-offload example: cold TTFT 6.31 s → warm 0.148 s once cache populated [7] | Assumes a GPU is present and the goal is keeping it fed; not designed for CPU-only compute |
| **Mooncake (Kimi/Moonshot + Tsinghua)** | KVCache-centric **disaggregated** prefill/decode; pools **CPU, DRAM, SSD, RDMA** of the GPU cluster into "Mooncake Store" [8] | GPU cluster (HBM + NICs) | No — explicitly harvests *underutilized* CPU/DRAM/SSD *around* GPUs | Up to **525% throughput** increase in simulated scenarios under SLOs; **75% more requests** under real Kimi workloads [8] | Datacenter-scale, GPU-cluster design ("trade storage for computation"); irrelevant to a single CPU box |
| **MemGPT / Letta** | **Application/token layer** — virtual context management; core/recall/archival memory via tool calls [9] | LLM context window ("physical context") | N/A (engine-agnostic) | Introduced OS-style paging of *text* into the prompt; Letta commercialized it ($10M seed, Sept 2024) **[vendor-reported]** [9] | Decides *what text the model sees*; does **not** manage the physical KV-tensor memory or tier it across DRAM/NVMe |

### 1c. Concrete white-space

Plot the incumbents on two axes — *(is it KV-cache-aware?)* × *(is CPU DRAM/NVMe the primary tier or GPU-spillover?)*:

- **KV-aware + GPU-first:** LMCache, Mooncake (occupied).
- **Not KV-aware + CPU/disk-primary:** Redis, Ignite, Alluxio, Chronicle, RocksDB, Hazelcast (occupied — but content-agnostic).
- **KV-aware + CPU-first (DRAM/NVMe as tier-0):** **empty.**
- **App-layer memory:** MemGPT/Letta (orthogonal — composes *above* any of these).

The unoccupied quadrant is a **KV-cache-native memory manager whose primary tiers are commodity DRAM and NVMe**, targeting CPU-first engines (llama.cpp/GGUF), with prefix-reuse-aware placement, model/quant-keyed cache identity, and NVMe-backed persistence of long-context KV across sessions. This matters because the dominant open CPU engine, llama.cpp, is explicitly the "industry standard for high-performance CPU inference" while vLLM's own guidance is that it "is not intended for CPU-based inference and has not been optimized for CPU performance" [15] — i.e., the CPU-first serving stack lacks the tiered-KV layer that vLLM gets from LMCache.

---

## Part 2 — Fintech pains: batch vs interactive, and does CPU-first long-context help?

The value prop of CPU-first long context is real **only** where the workload is (a) long-context / prefix-reuse-heavy, (b) latency-tolerant (batch or human-in-the-loop), and (c) privacy/cost-constrained against cloud GPUs. It is **not** viable on the real-time authorization path.

| Fintech workload | Batch or interactive? | Long-context? | Latency budget | CPU-first long-context fit |
|---|---|---|---|---|
| **Antifraud (transaction authorization)** | Real-time streaming | No (short feature vectors) | **Sub-10–25 ms** — Visa reportedly targets <~25 ms; XGBoost scores in ~0.6 ms on CPU [12] | **Poor.** LLMs are far too slow on the auth path; classical models own it. LLM/GNN work is pushed to batch (GNN batch scorer ~28.4 ms CPU) [12] |
| **Antifraud (ring detection, overnight ACH/investigation)** | Batch | Often yes (long transaction histories, narratives) | Minutes–hours | **Good.** Heavy reasoning is already batch-relegated [12]; long histories + on-prem privacy favor CPU-first |
| **Contract analysis / CLM** | Interactive but latency-tolerant (human reviewer) | **Yes** (whole contracts, clause libraries) | Seconds acceptable | **Strong.** Legal-AI market $3.11B (2025) → $10.82B (2030) at 28.3% CAGR [10], with contract drafting/review the fastest-growing application at 31.8% CAGR [10] |
| **RAG over regulatory documents** | Interactive Q&A + batch ingestion | **Yes** (large regulatory corpora; long retrieved contexts) | Seconds acceptable | **Strong.** Domain systems like FinSage target regulatory-filing QA over heterogeneous financial docs [14]; auditability/grounding demand on-prem, prefix-reusable context |
| **Transaction processing (payments)** | Real-time, irrevocable | No | **Milliseconds** (instant settlement) | **Poor for the core rail.** FedNow surpassed 1,400 participants with combined instant-payment daily volumes exceeding 1M transactions [16]; irrevocability leaves no time for LLM reasoning inline |
| **Agentic systems (back-office ops, reconciliation, research)** | Mixed; much is batch/async | **Yes** (long tool traces, memory, documents) | Seconds–minutes | **Strong.** Agentic-AI-in-financial-services market ~$5.51B (2025) → $7.78B (2026) → $43.52B (2031) at 41.12% CAGR [11]; fraud/AML is the largest application slice at 28.65% of 2025 revenue [11] |

**Key nuances, honestly stated:**
- The industry pattern is explicitly **tiered**: cheap fast models on the real-time path, LLMs/GNNs in batch [12]. So "CPU-first long context" is an *analytical/back-office* play in fintech, not a payments-rail play.
- RAG **adds** latency (longer prompts → more input tokens), which the fraud literature flags as a cost [13] — but this is tolerable in the interactive/batch cases above, and prefix-reuse caching (the exact thing a KV-memory-OS optimizes) directly attacks that cost.
- **Compliance is a structural tailwind for on-prem/CPU-first:** fraud research deliberately studies open-weight, on-premise LLMs "considering the sensitive nature of financial data, which often must remain strictly in-house for compliance" [13].
- Real-time payments are growing fast (>50% YoY in 2025; global volumes projected toward ~$100T by 2029 per Juniper) [17], enlarging the *batch* analytics/AML surface even where the inline rail stays classical.

---

## Part 3 — Democratization wedge: the local/edge LLM trend

The "solo devs vs giants" beachhead is a measurable, primary-source-verifiable movement, though several headline growth figures are vendor-reported.

- **llama.cpp** (the CPU-first engine): **119,247 GitHub stars / 20,217 forks** as of this note, described simply as "LLM inference in C/C++" [18]. It targets "state-of-the-art performance on a wide range of hardware — locally and in the cloud," runs on CPU via hand-tuned SIMD (AVX2/AVX-512/NEON), and supports 1.5-bit through 8-bit integer quantization via the GGUF format [18].
- **Ollama** (the local-runner platform): **175,445 GitHub stars** as of this note; its own description now lists Kimi-K2.6, GLM-5.1, MiniMax, DeepSeek, gpt-oss, Qwen, and Gemma [19]. Ecosystem/adoption figures such as ~52M monthly downloads and ~135k GGUF models on Hugging Face are **[vendor-reported]** and should be treated as directional.
- **GGUF quantization economics** make commodity hardware viable: 4-bit quantization cuts model size by roughly 70–75%, so a 7B model needs ~5 GB RAM, a 13B ~9–10 GB, and a 70B ~40–45 GB in 4-bit **[vendor-reported rule-of-thumb, consistent across llama.cpp community docs]** [18]. This is precisely the size class that fits in a workstation's DRAM.
- **SLM-first enterprise shift:** Gartner forecasts that by 2027 organizations will use small, task-specific models ~3x more than general-purpose LLMs; Microsoft's Phi-3.5-mini is cited as matching GPT-3.5-class quality with ~98% less compute; serving a 7B SLM is ~10–30x cheaper than a 70–175B model [20] **[analyst/secondary]**.
- **Regulatory + privacy pull:** the EU AI Act's general-purpose-AI provisions (applicable Aug 2025) make data residency a compliance question, pushing regulated sectors — finance among the earliest — toward local inference [20].

**Wedge logic:** local models are now "good enough" for the *batch/interactive long-context* fintech tasks in Part 2, run on CPU via llama.cpp/GGUF, and are adopted through Ollama-class tooling built explicitly "for the solo developer." The missing piece for *long* context on these boxes is exactly the tiered KV-memory layer that GPU users get from LMCache/vLLM — which is the product opening.

---

## Part 4 — Positioning statement

> **An LLM memory OS for CPU-first long-context inference.** A KV-cache-native memory manager that turns commodity **DRAM + NVMe into the *primary* tiers** (not GPU spillover) for llama.cpp/GGUF-class engines — placing, persisting, and reusing attention KV by **token-prefix, model, and quantization identity** rather than by opaque recency. It gives a solo developer or a compliance-bound fintech team the ability to serve 100k-token RAG, contract-analysis, regulatory-QA, and back-office agent workloads on a sub-$5k CPU box, on-premise, instead of renting H100s.

**Where it wins (defensible):**
1. **The empty quadrant:** KV-aware **and** CPU-first. LMCache/Mooncake own KV-aware-but-GPU-first [7][8]; Redis/Ignite/Alluxio/Chronicle/RocksDB/Hazelcast own CPU/disk-tiering-but-content-agnostic [1][2][3][4][5][6]; MemGPT/Letta own the app layer [9]. No incumbent occupies the intersection.
2. **Rides the CPU engine that already won locally:** llama.cpp (119k stars) + Ollama (175k stars) have distribution; neither ships a tiered long-context KV layer, which is where vLLM depends on LMCache [15][18][19].
3. **Matches the fintech workloads that are actually addressable:** the batch/interactive, long-context, privacy-bound tasks (contract/CLM, regulatory RAG, AML/fraud investigation, agents) — not the sub-25 ms payments/auth rail [10][11][12][13][14].

**Where it does *not* win (be honest):** the real-time transaction-authorization and instant-payments path (classical ms-latency models own it) [12][16]; and CPU decode remains **memory-bandwidth-bound**, so the win is concentrated in prefix-reuse-heavy, latency-tolerant workloads, not raw single-stream token throughput.

---

### Confidence summary
- **Established:** general tiering systems are content-agnostic (their own docs) [1–6]; LMCache/Mooncake are KV-aware but GPU-first [7][8]; MemGPT/Letta are app-layer [9]; llama.cpp/Ollama star counts [18][19]; vLLM's stated non-optimization for CPU [15]; fraud's tiered latency reality [12]; FedNow scale [16].
- **Vendor-reported / directional:** LMCache 15x, Ollama 52M downloads / 135k GGUF models, GGUF RAM rules-of-thumb, SLM cost multipliers [7][18][20].
- **Contested:** market sizings diverge widely by definition (legal-AI 2025 estimates range ~$1.9B–$4B; agentic-AI-in-FS scopes vary by an order of magnitude) — treat CAGRs as directional [10][11].
- **Unknown:** no public benchmark yet isolates *CPU-first, KV-cache-aware* long-context serving as a product category — the white-space is unvalidated by third parties, which is both the opportunity and the risk.

---

## ⚠️ Post-verification corrections
Adversarial fact-check flagged the following claims. Treat the corrected statements below as authoritative over the body text above.

- **[REVISED]** 2. Apache Ignite tiers fixed-size off-heap 'page memory' against a disk-based native-persistence superset using WAL, checkpointing, and Random-LRU page rotation.
  - **Correction:** Ignite tiers fixed-size off-heap page memory against a native-persistence disk superset via WAL and checkpointing, with page replacement done by a configurable algorithm - default CLOCK since v2.11, with Segmented-LRU also offered; Random-LRU is the deprecated legacy option, not the current mechanism.
  - *Evidence:* Ignite official docs confirm off-heap fixed-size 'page memory', native persistence as a disk superset that holds the full dataset (memory caches full/partial), WAL for immediate modifications, and background checkpointing of dirty pages. BUT the Ignite replacement-policies docs and the 2.11 release notes state Random-LRU is the LEGACY page-replacement algorithm with 'many disadvantages'; the DEFAULT since 2.11 is CLOCK, with Segmented-LRU also available.
- **[REVISED]** 7. In fraud detection, the real-time authorization path requires sub-10-to-25ms latency (Visa reportedly targets ~25ms; XGBoost scores in ~0.6ms on CPU), so LLMs and GNNs are relegated to batch workloads.
  - **Correction:** Tree models (XGBoost) score in sub-millisecond-to-low-ms on CPU while LLMs/GNNs are too slow for the real-time path and are relegated to batch - this holds. But Visa's publicly stated target is scoring in under ~100ms (not ~25ms); the ~25ms figure is an unverified secondary-blog claim, and the sub-10-25ms/0.6ms specifics rest on one 2026 preprint rather than a card-network primary source.
  - *Evidence:* The directional thrust is supported: a 2026 preprint (arXiv 2605.04076) specifies XGBoost as the real-time scorer at 0.6ms CPU inference and a GNN batch scorer at 28.4ms 'acceptable for non-real-time batch mode.' BUT the '~25ms Visa' figure comes from a personal blog (cesarsotovalero.net) hedged with 'reportedly'; Visa's own published Advanced Authorization evaluates risk 'in under 100 milliseconds' (arXiv 2506.10842 / Visa). The sub-10-25ms budget and 0.6ms figure trace to a single unrefereed preprint, and other industry sources cite <50ms scoring within a ~100-200ms authorization budget.
- **[REVISED]** 11. vLLM's official guidance is that it 'is not intended for CPU-based inference and has not been optimized for CPU performance,' while llama.cpp is the de facto high-performance CPU inference engine.
  - **Correction:** The quote is Red Hat's product documentation about running vLLM on OpenShift, not 'vLLM's official guidance' - and it is actually contradicted by vLLM's own docs, which treat CPU inference as a supported, actively optimized backend. Only the second clause (llama.cpp is the de facto high-performance CPU engine) stands.
  - *Evidence:* The exact quote appears in a RED HAT Developer article (developers.redhat.com, Jun 2025) as Red Hat's own warning for running vLLM on OpenShift 'for experimental purposes only' - NOT vLLM's upstream docs. vLLM's own official documentation (docs.vllm.ai/.../installation/cpu) actively supports and optimizes CPU inference across x86/ARM/Apple Silicon/IBM Z (pre-built AVX512/AVX2 wheels, ZenDNN kernels, NUMA/perf tuning, a CPU benchmark dashboard) and contains no such disclaimer. The llama.cpp-as-de-facto-CPU-engine half is well-supported (e.g., KServe issue #5334).
- **[REVISED]** 12. FedNow surpassed 1,400 participants with combined U.S. instant-payment daily volumes exceeding one million transactions, and real-time payment volumes grew more than 50% year-on-year in 2025.
  - **Correction:** FedNow surpassed 1,400 participants (correct), but processes only ~27-30K payments/day (it hit 1M+ settled payments per quarter, not per day); the >1M daily figure is the combined U.S. total dominated by RTP's ~1.36M/day. U.S. real-time payment volumes grew far more than 50% in 2025 (FedNow ~460%+, RTP >400% by value) - '>50%' is technically true but understates reality by roughly 10x.
  - *Evidence:* Federal Reserve / FRBServices confirm FedNow passed 1,400 participants at its July 2025 two-year mark (nearing 1,600 by year-end). But FedNow itself crossed one million settled payments per QUARTER in Q1 2025 (2M in Q2), with DAILY volume only ~27,000-30,000. The >1M daily figure is RTP's (The Clearing House ~1.36M/day, Q4 2025). Reported 2025 growth was ~460-645% YoY for FedNow and >400% in daily value for RTP - far above 50%.
- **[REVISED]** 14. The KV-cache-aware AND CPU-first (DRAM/NVMe as primary tier) quadrant is unoccupied: GPU-first incumbents (LMCache, Mooncake) and content-agnostic tiering systems (Redis, Ignite, Alluxio, Chronicle, RocksDB, Hazelcast) leave it empty.
  - **Correction:** The defensible differentiator is CPU-PRIMARY / GPU-optional operation plus a solo-dev/privacy focus; the quadrant is UNDERSERVED rather than literally unoccupied, since LMCache already provides KV-aware single-node tiering that spills to CPU DRAM and NVMe (just as a GPU spill tier, not as the primary compute substrate).
  - *Evidence:* This is an analytical positioning claim, not a primary-source fact, so it fails the support-by-default test. Moreover LMCache (per its own architecture docs) is already a KV-cache-aware, systems-level manager that offloads to CPU DRAM and local NVMe and can run single-node - so KV-aware single-node CPU/NVMe tiering is not literally 'unoccupied.' The note itself self-corrects the equivalent internal claim (its claim 12) to soften 'unoccupied' to 'underserved.'

---

## Sources (this note)

[1] Auto Tiering — Redis Enterprise Documentation — https://redis.io/docs/latest/operate/rs/7.4/databases/auto-tiering/ (primary) — Redis Auto Tiering (ex Redis on Flash) tiers hot data in DRAM and warm values on NVMe/SATA SSD via Speedb; enterprise-only; recency-based placement.
[2] Multi-Tier Storage — Apache Ignite — https://ignite.apache.org/arch/multi-tier-storage.html (primary) — Ignite off-heap page memory + native persistence superset on disk; WAL/checkpointing; Random-LRU page rotation; content-agnostic tiering.
[3] Alluxio Architecture: A Decentralized Data Acceleration Layer for the AI Era (DORA whitepaper) — https://www.alluxio.io/whitepaper/alluxio-architecture-a-decentralized-data-acceleration-layer-for-the-ai-era (primary) — Alluxio DORA page-level distributed cache accelerates model-weight loading and training data (not runtime KV cache); ~90%+ GPU utilization, 10x model-load speedups.
[4] Chronicle Queue — Chronicle Software / OpenHFT GitHub — https://github.com/OpenHFT/Chronicle-Queue (primary) — Chronicle Queue/Map off-heap memory-mapped, GC-free, disk-backed IPC/KV store; sub-40us queue latency, ~40ns inter-process reads; a KV/messaging store, not an inference cache.
[5] Block Cache — facebook/rocksdb Wiki — https://github.com/facebook/rocksdb/wiki/Block-Cache (primary) — RocksDB LSM-tree MemTable→SST tiering with LRU/Clock block cache and optional compressed second tier; tiers disk blocks by recency, not attention tensors.
[6] Tiered Storage Overview — Hazelcast Documentation — https://docs.hazelcast.com/hazelcast/5.5/tiered-storage/overview (primary) — Hazelcast Tiered Storage HybridLog spans NATIVE off-heap memory + NVMe SSD, LRU spill; NVMe-only; TTL/eviction unsupported; object grid, not KV-aware.
[7] Architecture Overview — LMCache Documentation — https://docs.lmcache.ai/developer_guide/architecture.html (primary) — LMCache tiers GPU Memory → CPU DRAM → local disk/NVMe → remote (Redis/Mooncake/InfiniStore); GPU HBM is tier-0; connector integrated into vLLM; TTFT cold 6.31s vs warm 0.148s example.
[8] Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving (arXiv 2407.00079) — https://arxiv.org/abs/2407.00079 (primary) — Up to 525% throughput increase in simulated scenarios under SLOs; 75% more requests under real Kimi workloads; pools GPU-cluster CPU/DRAM/SSD/RDMA into Mooncake Store.
[9] MemGPT: Towards LLMs as Operating Systems (arXiv 2310.08560) — https://arxiv.org/abs/2310.08560 (primary) — MemGPT/Letta virtual context management with core/recall/archival memory tiers via tool calls at the application/token layer, not the KV-tensor layer.
[10] Legal AI Software Market Report 2025-2030 — MarketsandMarkets — https://www.marketsandmarkets.com/Market-Reports/legal-ai-software-market-88725278.html (secondary) — Legal-AI software $3.11B (2025) → $10.82B (2030) at 28.3% CAGR; contract drafting/review fastest-growing application at 31.8% CAGR.
[11] Agentic AI in Financial Services Market — Mordor Intelligence — https://www.mordorintelligence.com/industry-reports/agentic-artificial-intelligence-in-financial-services-market (secondary) — Agentic AI in FS ~$5.51B (2025), $7.78B (2026), $43.52B (2031) at 41.12% CAGR; fraud/AML largest application at 28.65% of 2025 revenue.
[12] A Regulatory Governance Framework for AI-Driven Financial Fraud Detection (arXiv 2605.04076) — https://arxiv.org/pdf/2605.04076 (primary) — Real-time fraud scoring needs sub-10-25ms (Visa ~25ms; XGBoost 0.6ms CPU); GNN batch scorer 28.4ms CPU; heavy models relegated to batch.
[13] Understanding Structured Financial Data with LLMs: A Case Study on Fraud Detection (arXiv 2512.13040) — https://arxiv.org/abs/2512.13040 (primary) — RAG increases prompt length and latency for LLM fraud tasks; study uses open-weight on-premise LLMs because financial data must stay in-house for compliance.
[14] FinSage: A Multi-aspect RAG System for Financial Filings Question Answering (arXiv 2504.14493) — https://arxiv.org/pdf/2504.14493 (primary) — Domain-specific RAG over heterogeneous financial/regulatory filings as an interactive+batch, long-context workload requiring grounding/auditability.
[15] How to run vLLM on CPUs with OpenShift for GPU-free inference — Red Hat Developer — https://developers.redhat.com/articles/2025/06/17/how-run-vllm-cpus-openshift-gpu-free-inference (primary) — Quotes vLLM stance: 'not intended for CPU-based inference and has not been optimized for CPU performance'; CPU use is experimental only.
[16] FedNow Service: Two Years of Growth and Innovation — Federal Reserve Financial Services — https://www.frbservices.org/news/fed360/issues/071625/fednow-service-two-years-growth-innovation (primary) — FedNow surpassed 1,400 participants; combined U.S. instant-payment daily volumes exceed one million transactions; irrevocable instant settlement.
[17] The limits of fraud prevention as payments become instant — Electronic Payments International — https://www.electronicpaymentsinternational.com/comment/limits-of-feaud-prevention-as-payments-become-instant/ (secondary) — Real-time payment volumes grew >50% YoY in 2025; global volumes projected toward ~$100T by 2029 (Juniper); Zelle ~$1B fraud losses.
[18] ggml-org/llama.cpp — GitHub (API) — https://github.com/ggml-org/llama.cpp (primary) — llama.cpp 119,247 stars / 20,217 forks; CPU-first C/C++ engine with SIMD and 1.5-8 bit GGUF quantization.
[19] ollama/ollama — GitHub (API) — https://github.com/ollama/ollama (primary) — Ollama 175,445 stars; local-runner platform for Kimi/GLM/DeepSeek/Qwen/Gemma/gpt-oss models, built for solo developers.
[20] Small language models: Rethinking enterprise AI architecture — InfoWorld — https://www.infoworld.com/article/4160404/small-language-models-rethinking-enterprise-ai-architecture.html (secondary) — Gartner: by 2027 orgs use task-specific models ~3x more than general LLMs; Phi-3.5-mini ~GPT-3.5 with ~98% less compute; 7B SLM ~10-30x cheaper than 70-175B; EU AI Act privacy pull.
