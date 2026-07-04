<!-- Generated from deep-research workflow. Adversarial verification: {'CONFIRMED': 14, 'REVISED': 2}. -->
# Long-Context LLM Memory on CPU-First Hardware: A Frontier Map

*Feasibility research note — 2026-07. Scope: techniques that let long-context inference run on cheap, CPU-heavy hardware, organized into three families, with an eye to what is genuinely unsolved.*

## Framing: two problems people conflate, and one hardware wall

Long-context work fails for **two independent reasons**, and most techniques attack only one:

1. **Capacity** — the KV cache grows linearly with sequence length and quickly exceeds device memory; per-token decode is memory-bandwidth-bound because every step re-streams weights + the whole KV cache while doing little arithmetic [22].
2. **Context rot** — even when a model *can* ingest a long context, it does not use it uniformly. "Lost in the middle" showed a U-shaped recall curve (accuracy high at the edges of the context, sagging in the middle) [18]; the 2025 Chroma "Context Rot" report reproduced non-uniform degradation with input length across 18 frontier models (GPT-4.1, Claude 4, Gemini 2.5, Qwen3) on tasks as simple as retrieval and text replication [19]. Capacity techniques do **nothing** for this; they can even worsen it.

**The CPU-first crux is bandwidth, not FLOPs.** An H100 SXM streams HBM3 at 3.35 TB/s [20]; a top-end 12-channel DDR5-4800 EPYC "Genoa" socket peaks at ~460.8 GB/s *theoretical* (38.4 GB/s/channel × 12), and real-world well below [21] — roughly a 7× gap per socket, larger against multi-GPU HBM. Since decode is memory-bound [22], CPU-first long context lives or dies on **how many bytes must be streamed per generated token**. That single lens explains why each family fits (or doesn't) cheap hardware.

---

## Family 1 — KV-cache tiering / offloading (systems layer)

These move KV/weights across GPU↔DRAM↔NVMe. They solve **capacity**, never **context rot**, and are almost all **throughput-optimized** (batch), not latency-optimized (interactive).

### vLLM PagedAttention [1]
- **Mechanism:** Splits each request's KV cache into fixed-size *blocks* stored non-contiguously, managed like OS virtual-memory pages — enabling on-demand allocation, near-zero fragmentation, and copy-on-write sharing across sequences/requests. Reported 2–4× throughput over FasterTransformer/Orca at equal latency [1].
- **Solves:** internal/external KV fragmentation; memory sharing (parallel sampling, shared prefixes). **This is the "virtual memory for LLM KV" metaphor, realized.**
- **Does NOT solve:** the *total* KV footprint (paging reduces waste, not fundamental size); context rot; long-range quality. It changes the KV layout to non-contiguous, forcing custom attention kernels — the explicit critique motivating vAttention, which argues for using CUDA virtual-memory to keep KV contiguous [2].
- **Latency/throughput:** primarily throughput (larger batches); latency-neutral. **CPU dependence:** PagedAttention itself paginates *within GPU HBM*; CPU/NVMe tiering is a separate vLLM "swap"/offload feature (and increasingly delegated to LMCache). **Maturity/license:** de-facto industry standard, Apache-2.0.

### FlexGen [3]
- **Mechanism:** Single-GPU high-throughput offloading; a linear-program solver schedules weights/activations/KV across GPU+CPU+disk, plus 4-bit compression of weights and KV.
- **Solves:** running a 175B model on one 16 GB GPU — up to **100× higher max throughput** than prior offloading systems, hitting ~1 token/s for OPT-175B on a T4 [3].
- **Does NOT solve:** latency (explicitly "latency-insensitive, batched" workloads); context rot; modern architectures (research artifact).
- **Latency/throughput:** extreme throughput, terrible latency. **CPU dependence:** high — CPU DRAM + SSD are first-class tiers. **Maturity/license:** ICML'23 research code (Apache-2.0), largely superseded; valuable as the proof that commodity-hardware offloading works.

### DeepSpeed ZeRO-Inference [4]
- **Mechanism:** Layer-by-layer streaming of weights from CPU/NVMe over PCIe with prefetch; adds 4-bit weight quantization + KV-cache offload (≥ v0.10.3), up to ~20× throughput vs its own baseline [4].
- **Solves:** fitting hundred-billion-parameter models on a single GPU by using DRAM+NVMe as capacity; large batches (weights offloaded, GPU holds activations) [4].
- **Does NOT solve:** single-request latency (throughput-oriented); context rot. Third-party long-context tests report catastrophic cliffs when the KV spills DRAM→SSD (one study cites a ~97% throughput drop at batch 32 once host→SSD swapping kicks in) [4].
- **Latency/throughput:** throughput. **CPU/NVMe dependence:** high (the whole point). **Maturity/license:** mature (Microsoft, Apache-2.0), but somewhat dormant relative to vLLM/LMCache for serving.

### LMCache [5]
- **Mechanism:** Extracts KV out of GPU into a **tiered hierarchy** (GPU→CPU DRAM→local disk→remote store), reusing prefixes across queries/sessions/engines and transferring KV for prefill–decode disaggregation (NVLink/RDMA/TCP via NIXL). With vLLM: up to **15× throughput** on multi-round QA / doc analysis [5].
- **Solves:** repeated-prefill cost and TTFT via cross-request KV reuse; capacity via tiering. Production-honest finding: industry-standard *context truncation* halves prefix cache-hit ratio [5].
- **Does NOT solve:** context rot; per-token decode bandwidth on the hot path.
- **Latency/throughput:** improves TTFT (prefill reuse) *and* throughput. **CPU dependence:** DRAM/disk are core tiers → strong CPU-first relevance. **Maturity/license:** production, Apache-2.0, MLSys 2026 invited talk; integrated into vLLM/SGLang.

### Mooncake [6]
- **Mechanism:** KVCache-centric *disaggregated* serving (separate prefill vs decode clusters) that pools idle CPU/DRAM/SSD across the cluster as a distributed KV store, with an SLO-aware scheduler and prediction-based early rejection under overload. Powers Moonshot's Kimi.
- **Solves:** cluster-scale throughput under SLOs — **+59% to +498% effective request capacity** vs baselines; runs across thousands of nodes, >100B tokens/day [6].
- **Does NOT solve:** context rot; single-node CPU-first deployment (it's a datacenter architecture).
- **Latency/throughput:** goodput under latency SLOs. **CPU dependence:** uses CPU/DRAM/SSD as cache substrate, but assumes a GPU fleet. **Maturity/license:** production at scale, Apache-2.0 (Transfer Engine open-sourced Nov 2024; ACM ToS 2025).

---

## Family 2 — Sparse / eviction attention (algorithmic layer)

These bound the tokens attended-to (or cached) per step. Crucially for CPU-first: **reducing tokens touched per step directly cuts bytes streamed per token**, so this is the family most able to relieve the DDR5 bandwidth wall — and several genuinely help *interactive* latency, not just throughput. Reported quality retention comes almost entirely from needle-in-haystack / perplexity / LongBench-style tests, which the context-rot work suggests overstate real-world robustness [19].

### StreamingLLM (attention sinks) [7]
- **Heuristic:** Keep the first few tokens ("attention sinks" — softmax must dump probability mass somewhere) + a sliding window of recent KV. Just **4 initial tokens** suffice.
- **Quality/sparsity:** stable perplexity out to **4M+ tokens** with a fixed cache; up to **22.2× speedup** vs sliding-window recompute [7]. But it is *not* long-range recall — evicted middle tokens are gone; it stabilizes streaming, it does not remember.
- **Interactive latency:** yes — bounded cache = constant per-token cost. **CPU fit:** high (tiny fixed cache). **Maturity/license:** ICLR'24, MIT; the sink phenomenon is widely reproduced and baked into many inference stacks.

### H2O (Heavy-Hitter Oracle) [8]
- **Heuristic:** Evict tokens with lowest cumulative attention; keep "heavy hitters" + recent window (framed as a submodular problem with guarantees).
- **Quality/sparsity:** ~**20% budget** retains quality on OPT/LLaMA/GPT-NeoX; up to **29×** throughput vs DeepSpeed-ZeRO/HF-Accelerate and **3×** vs FlexGen, latency up to **1.9×** [8].
- **Does NOT solve:** context rot; permanent eviction is irreversible — mis-evicted tokens can't be recovered (the critique Quest raises). **Interactive latency:** yes (smaller cache streamed). **CPU fit:** high. **Maturity/license:** NeurIPS'23, academic reference impl; concepts widely adopted.

### Scissorhands [10]
- **Heuristic:** "Persistence of importance" — tokens pivotal at one step stay pivotal; keep those at a fixed budget, no fine-tuning.
- **Quality/sparsity:** up to **5× KV reduction** without quality loss; **20×** combined with 4-bit quantization [10].
- **Does NOT solve:** context rot; same permanent-eviction risk. **Interactive latency:** yes. **CPU fit:** high. **Maturity/license:** NeurIPS'23 research.

### SnapKV [9]
- **Heuristic:** At the *end* of the prompt, use an "observation window" to detect which prompt KV each head attends to, then keep only those clustered positions.
- **Quality/sparsity:** matches baseline on **16 long-seq datasets**; **3.6×** faster generation and **8.2×** better memory at 16K; up to **380K tokens on one A100-80GB**; claims robustness to lost-in-the-middle in RAG [9].
- **Does NOT solve:** cases where the model is inherently weak at long context; it also does not compress the prompt *prefill* itself — limiting gains when the prompt alone is enormous [9]. **Interactive latency:** yes (compresses before decode). **CPU fit:** high. **Maturity/license:** NeurIPS'24 research.

### Quest [11]
- **Heuristic:** Query-*aware* page selection — track per-page min/max key vectors, estimate each page's criticality against the current query, load only **top-k** pages for attention. Explicitly rejects permanent eviction as lossy.
- **Quality/sparsity:** high accuracy at a **~1% token budget**; up to **2.23× self-attention speedup → 7.03× lower attention latency** with negligible loss on long-dependency tasks [11].
- **Does NOT solve capacity:** critically, Quest **keeps the full KV in memory** and only reduces what's *loaded/computed* per step — it's a bandwidth/compute reducer, not a footprint reducer. Doesn't fix context rot. **Interactive latency:** strongly yes. **CPU fit:** conceptually excellent for CPU-first (stream only top-k pages from DDR5/NVMe), though the impl targets GPU. **Maturity/license:** ICML'24, MIT (mit-han-lab).

### InfLLM [12]
- **Heuristic:** Training-free block memory — pack distant KV into blocks, represent each by its highest-attention tokens, offload blocks to additional (CPU) memory, and look up only relevant blocks + initial sinks + local window per step. A **bridge between Family 1 (offload) and Family 2 (sparse retrieval)**.
- **Quality/sparsity:** extends few-thousand-token models to **1,024,000 tokens** training-free, matching continually-pretrained long-context baselines [12].
- **Does NOT solve:** context rot fully (retrieval hit-rate dependent); adds lookup latency. **Interactive latency:** helps by capping active window. **CPU fit:** high — explicitly offloads memory units to host memory. **Maturity/license:** NeurIPS'24 research.

---

## Family 3 — Memoryless / streaming-state + external memory

Two very different things live here: (a) **fixed-state architectures** with O(1) memory in sequence length N — the ideal CPU-first shape, but with a proven recall ceiling; and (b) **external-memory orchestration** (MemGPT/Letta) that pages an *external* store into a normal model's context.

### Mamba / S4 (selective state space models) [13]
- **State vs N:** fixed-size latent state, **linear** scaling in N, **no KV cache** — per-token memory traffic is constant regardless of context length. Reported **5× higher generation throughput** than Transformers; Mamba-3B matches Transformers *twice its size* [13].
- **CPU fit:** best-in-class in principle — constant bytes/token is exactly what DDR5 wants.
- **Known long-range gap:** the fixed state is a bottleneck for exact recall. "Repeat After Me" proves a 2-layer Transformer can copy exponentially long strings while fixed-state SSMs are *fundamentally limited*, and shows pretrained SSMs are dramatically worse at copying/retrieving from context [15]. So Mamba trades capacity for recall fidelity — a different failure mode than context rot, not an escape from it.
- **Maturity/license:** widely adopted architecture, Apache-2.0; original paper trained up to ~3B [13]. Pure-SSM frontier LLMs remain rare; hybrids dominate.

### RWKV (linear attention as an RNN) [14]
- **State vs N:** reformulates attention as linear/channel-directed, runs as an RNN at inference with **constant compute + memory per token**; parallelizable like a Transformer at train time. First non-Transformer scaled to **14B** (largest dense RNN at the time), on par with similar-size Transformers [14].
- **CPU fit:** excellent (constant state, no growing KV).
- **Known gap:** authors flag that linear attention **limits how much prompt information carries over**, making prompt design more critical — i.e., weaker in-context precision than full attention [14], consistent with the SSM copying result [15].
- **Maturity/license:** Apache-2.0, active community (multiple generations), Linux Foundation-affiliated.

### Linear attention (general class)
- **State vs N:** kernel/feature-map attention with a running summary state → O(1) per-step memory, O(N) total. Same trade: cheap streaming, lossy associative recall vs softmax attention [15]. The pragmatic industry answer is **hybrids** (interleave a few full-attention/retrieval heads with SSM/linear layers) to buy back exact recall — the direction most frontier "efficient" models have taken.

### MemGPT / Letta [16][17]
- **Mechanism:** *Virtual context management* — an "LLM OS" that pages between in-context "main memory" and external "disk" (vector/archival store) via function calls and interrupts, handling "page faults" to pull missing history into context [16]. Not an architecture — an **orchestration layer over any model**.
- **State vs N:** in-context state stays **bounded and constant**; unbounded history lives externally and is retrieved on demand.
- **This is the second realization of the OS metaphor — "virtual memory for the *context window itself*."** And because it keeps only *relevant* material in-context, it is arguably the most direct structural attack on **context rot** — sidestepping the lost-in-the-middle regime [18] by never filling the middle.
- **Known gaps:** quality is bounded by retrieval precision and the base model's tool-use reliability; multi-hop reasoning over paged-out facts can miss; it inherits any recall the underlying model lacks. **CPU fit:** high — model-agnostic, works over small/local models; the memory tiering is I/O, not HBM.
- **Maturity/license:** MemGPT (2023) → **Letta**, $10M seed Sept 2024 (Felicis, Founders Fund, YC) [17]; Apache-2.0 framework; core/archival memory, evolving toward git-backed "MemFS." Production coding-agent deployments reported [17].

---

## Comparison table

| Family | Exemplar | Solves capacity? | Solves context rot? | CPU-first fit | Maturity / license | White-space it leaves |
|---|---|---|---|---|---|---|
| 1 Tiering | **PagedAttention/vLLM** [1] | Reduces *waste*, not footprint | No | Med (GPU-mem paging; CPU tiering bolted on) | Standard, Apache-2.0 | Latency-first CPU tiering; contiguous-layout kernels [2] |
| 1 Tiering | **FlexGen** [3] | Yes (GPU+CPU+disk) | No | High (throughput only) | Research, Apache-2.0 | Interactive (not batch) CPU offload |
| 1 Tiering | **ZeRO-Inference** [4] | Yes (DRAM+NVMe) | No | High (throughput; SSD cliffs) | Mature, Apache-2.0 | Latency; graceful KV spill |
| 1 Tiering | **LMCache** [5] | Yes (tiered reuse) | No | High (DRAM/disk tiers) | Production, Apache-2.0 | Rot-aware cache admission |
| 1 Tiering | **Mooncake** [6] | Yes (cluster pool) | No | Low (needs GPU fleet) | Production, Apache-2.0 | Single-node CPU analogue |
| 2 Sparse | **StreamingLLM** [7] | Yes (fixed cache) | No (forgets middle) | High | ICLR'24, MIT | Retrieval, not just sink+window |
| 2 Sparse | **H2O** [8] | Yes (~20% budget) | No | High | NeurIPS'23 research | Reversible eviction |
| 2 Sparse | **Scissorhands** [10] | Yes (5–20×) | No | High | NeurIPS'23 research | Robustness on agentic tasks |
| 2 Sparse | **SnapKV** [9] | Yes (8.2× mem@16K) | Partial (RAG claim) | High | NeurIPS'24 research | Prompt-prefill compression |
| 2 Sparse | **Quest** [11] | No (full KV kept) | No | High *concept* (stream top-k) | ICML'24, MIT | Query-aware selection *over offloaded* KV |
| 2 Sparse | **InfLLM** [12] | Yes (block offload) | Partial (retrieval) | High (offloads to host) | NeurIPS'24 research | Productionizing the bridge |
| 3 State | **Mamba/S4** [13] | Yes (O(1) state) | Reframes, not solves | Highest | Adopted, Apache-2.0 | Closing the copy/recall gap [15] |
| 3 State | **RWKV** [14] | Yes (O(1) state) | Reframes, not solves | Highest | Mature, Apache-2.0 | In-context precision |
| 3 State | **Linear attn (hybrids)** | Yes | Partial (with attn heads) | High | Emerging | Best attn/SSM ratio for CPU |
| 3 External | **MemGPT/Letta** [16][17] | Yes (external store) | **Yes, structurally** | High (model-agnostic) | Startup, Apache-2.0 | Unifying with KV-tiering + eviction |

---

## Where the metaphor is already realized, and where white-space actually remains

**The "OS / virtual memory for LLM context" metaphor is taken — twice, at two different layers.** *PagedAttention* realizes it at the **byte layer**: KV blocks as pages, tokens as bytes, requests as processes, with paging/sharing/copy-on-write inside device memory [1]. *MemGPT/Letta* realizes it at the **semantic layer**: the context window is physical memory, an external store is disk, retrieval calls are page faults, interrupts are the scheduler [16]. Anyone pitching "an OS for context" as novel is re-deriving 2023 work.

**Genuine white-space — and it clusters exactly on the CPU-first bandwidth wall:**

1. **Query-aware retrieval *over offloaded* KV as the primary CPU path.** Quest proves ~1% of pages suffice per step [11]; InfLLM proves block-retrieval + host offload reaches 1M tokens [12]; LMCache proves tiered KV movement is production-viable [5]. Nobody has cleanly fused them into a *latency-first* CPU-first engine that keeps full KV in DDR5/NVMe and streams only top-k blocks per token — the one design that turns the ~460 GB/s DDR5 ceiling [21] from fatal into adequate. This is the strongest near-term bet.

2. **Latency-first (not throughput-first) offloading.** Every Family-1 system optimizes batch throughput [3][4]; single-stream, long-context, *interactive* CPU decode is under-served. The regime cheap hardware actually needs is the one nobody targets.

3. **Rot-aware serving.** No layer here *measures* effective-context degradation and acts on it. Context rot is documented [18][19] but treated as a model property, not a serving-time control loop (retrieval + eviction + reranking against measured recall).

4. **Unifying the two OS layers with quality SLOs.** MemGPT decides *what* stays in context; KV-tiering decides *where bytes physically live*; eviction methods decide *which KV to keep* — no system spans semantic paging + physical tiering + eviction with a single quality guarantee.

5. **The right attention/SSM ratio for DDR5.** SSMs/RWKV give the ideal O(1) streaming shape [13][14] but a proven recall ceiling [15]; the open engineering question is the minimal full-attention (or retrieval-head) budget that restores exact recall while staying inside CPU bandwidth — a hybrid tuned to memory bandwidth, not FLOPs.

**Honest status.** *Established:* decode is memory-bandwidth-bound [22]; PagedAttention is the fragmentation fix and industry norm [1]; attention sinks are real and reproduced [7]; fixed-state models are provably weaker at copy/retrieval [15]. *Contested:* how much quality eviction/sparse methods truly retain on *realistic* long/agentic workloads — the headline retention numbers [8][9][10][11] come from benchmarks the context-rot work argues don't reflect real use [19]. *Unknown:* whether latency-first CPU-first long context is practically competitive at all, and whether hybrids close the recall gap without reintroducing a large KV cache. The feasibility verdict: **capacity on CPU is solved; interactive latency and effective-context quality on CPU are not — and that gap is the whole opportunity.**

---
*Sources are primary (arXiv papers, official vendor/framework docs, vendor spec sheets) except where noted; every quantitative claim above is cited to its source.*

---

## ⚠️ Post-verification corrections
Adversarial fact-check flagged the following claims. Treat the corrected statements below as authoritative over the body text above.

- **[REVISED]** 10. Quest attains near-lossless long-dependency accuracy at ~1% token budget with up to 2.23x self-attention speedup and 7.03x lower attention latency, keeping the full KV cache in memory (reducing bandwidth/compute, not footprint).
  - **Correction:** Quest keeps the entire KV cache in memory and, at a ~1-2K token budget (roughly 1% on long contexts), is near-lossless. But the speedup/latency attribution is stated wrong and with false confidence: the primary sources are internally inconsistent — the abstract says '2.23x self-attention speedup -> 7.03x inference-latency reduction' while the official GitHub README says '7.03x self-attention speedup -> 2.23x inference-latency reduction' (the latter is the logically consistent and commonly cited version). Either way, the 7.03x refers to inference latency, not 'attention latency' as the note states.
  - *Evidence:* Quest paper (arXiv:2406.10774, ICML'24). The abstract literally reads: 'Quest can achieve up to 2.23x self-attention speedup, which reduces inference latency by 7.03x.' So the 7.03x is overall INFERENCE latency, not 'attention latency.' However, the authors' own GitHub README (mit-han-lab/Quest) states the REVERSE assignment: 'up to 7.03x self-attention speedup ... reduces inference latency by 2.23x' — which is the logically consistent reading (end-to-end speedup cannot exceed the component speedup). The full-KV-cache retention ('retains all of the KV cache and selects part based on the current query') and ~1% budget ('budget of 1K tokens can achieve comparable performance as full KV cache') are correct.
- **[REVISED]** 15. MemGPT (now Letta; $10M seed Sept 2024 from Felicis, Founders Fund, and YC) implements OS-style virtual context management with page-fault-like retrieval between the context window and an external store.
  - **Correction:** Correct: '$10M seed in Sept 2024 led by Felicis, with participation from Sunflower Capital and Essence VC (plus angel investors).' Founders Fund and Y Combinator are not named as investors in the primary funding announcement and should be dropped (or flagged as unverified).
  - *Evidence:* Letta's own press release (PRNewswire, Sept 24 2024) and TechCrunch confirm: $10M seed, led by Felicis, Sept 2024 — all correct. But the primary announcement names participants as Sunflower Capital and Essence VC (plus angels incl. Jeff Dean, Clem Delangue), NOT Founders Fund or Y Combinator. Founders Fund/YC appear only in a secondary aggregator profile, contradicted by the primary source (the press release mentions YC only as a market statistic about its W24 batch). The MemGPT OS-inspired virtual-context / page-fault-style memory description is accurate.

---

## Sources (this note)

[1] Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) — https://arxiv.org/abs/2309.06180 (primary) — PagedAttention block/paging mechanism, KV sharing, 2-4x throughput vs FasterTransformer/Orca; the virtual-memory metaphor.
[2] vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention — https://arxiv.org/html/2405.04437v1 (primary) — Critique that PagedAttention's non-contiguous KV layout forces custom kernels; contiguous-layout alternative.
[3] FlexGen: High-Throughput Generative Inference of LLMs with a Single GPU — https://arxiv.org/abs/2303.06865 (primary) — GPU+CPU+disk offload via LP solver, 4-bit compression, 100x throughput, ~1 token/s OPT-175B on 16GB T4, throughput-only regime.
[4] ZeRO-Inference: Democratizing massive model inference (DeepSpeed official blog) — https://www.deepspeed.ai/2022/09/09/zero-inference.html (primary) — Layer-wise weight streaming from CPU/NVMe, 4-bit quant + KV offload, up to 20x throughput, throughput-oriented; SSD spill degradation.
[5] LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference — https://arxiv.org/abs/2510.09665 (primary) — Tiered GPU/CPU/disk/remote KV offload and reuse, PD disaggregation, up to 15x throughput with vLLM, context-truncation halves cache-hit ratio.
[6] Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving — https://arxiv.org/abs/2407.00079 (primary) — Prefill/decode disaggregation, pooled CPU/DRAM/SSD KV store, 59%-498% effective capacity, thousands of nodes, >100B tokens/day.
[7] Efficient Streaming Language Models with Attention Sinks (StreamingLLM) — https://arxiv.org/abs/2309.17453 (primary) — Attention-sink mechanism, 4 initial tokens + window, 4M+ tokens stable, 22.2x speedup vs recompute.
[8] H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs — https://arxiv.org/abs/2306.14048 (primary) — Attention sparsity, heavy-hitter eviction, ~20% budget, up to 29x/3x throughput, 1.9x latency, submodular formulation.
[9] SnapKV: LLM Knows What You are Looking for Before Generation — https://arxiv.org/abs/2404.14469 (primary) — Observation-window prompt compression, 3.6x gen speed, 8.2x memory at 16K, 380K on A100-80GB, 16 datasets, prefill-compression limitation.
[10] Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time — https://arxiv.org/abs/2305.17118 (primary) — Persistence-of-importance eviction, fixed budget no fine-tuning, 5x KV reduction, 20x with 4-bit.
[11] Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference — https://arxiv.org/abs/2406.10774 (primary) — Query-aware top-k page selection, ~1% budget, 2.23x self-attn speedup, 7.03x latency, keeps full KV (not eviction).
[12] InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory — https://arxiv.org/abs/2402.04617 (primary) — Block-level memory units offloaded and retrieved, training-free to 1,024,000 tokens; bridges offload+sparse retrieval.
[13] Mamba: Linear-Time Sequence Modeling with Selective State Spaces — https://arxiv.org/abs/2312.00752 (primary) — Fixed-state SSM, linear scaling, 5x throughput vs Transformers, Mamba-3B matches Transformers twice its size.
[14] RWKV: Reinventing RNNs for the Transformer Era — https://arxiv.org/abs/2305.13048 (primary) — Linear-attention RNN, constant per-token memory at inference, scaled to 14B (largest dense RNN), prompt-carryover limitation.
[15] Repeat After Me: Transformers are Better than State Space Models at Copying — https://arxiv.org/abs/2402.01032 (primary) — Theoretical + empirical proof fixed-state SSMs are fundamentally limited at copying/retrieval vs Transformers.
[16] MemGPT: Towards LLMs as Operating Systems — https://arxiv.org/abs/2310.08560 (primary) — Virtual context management, page-fault retrieval, interrupts, OS-for-context metaphor at the semantic layer.
[17] Letta (company site / MemGPT-is-now-Letta) + funding coverage — https://www.letta.com/blog/memgpt-and-letta/ (primary) — MemGPT became Letta; core/archival tiered memory; model-agnostic framework; production direction.
[18] Letta Emerges from Stealth with $10M (HPCwire/BigDATAwire) — https://www.hpcwire.com/bigdatawire/this-just-in/letta-emerges-from-stealth-with-10m-to-build-ai-agents-with-advanced-memory/ (secondary) — $10M seed September 2024 led by Felicis with Founders Fund and YC.
[19] Lost in the Middle: How Language Models Use Long Contexts — https://arxiv.org/abs/2307.03172 (primary) — U-shaped recall degradation; models fail to use middle-of-context information — the context-rot phenomenon.
[20] Context Rot: How Increasing Input Tokens Impacts LLM Performance (Chroma technical report, 2025) — https://research.trychroma.com/context-rot (primary) — 18 frontier models degrade non-uniformly with input length even on simple retrieval; benchmarks overstate real robustness.
[21] NVIDIA H100 Tensor Core GPU (official product/datasheet page) — https://www.nvidia.com/en-us/data-center/h100/ (primary) — H100 SXM HBM3 memory bandwidth of 3.35 TB/s.
[22] AMD EPYC 'Genoa' DDR5 bandwidth (WikiChip / Tom's Hardware) — https://www.tomshardware.com/news/amd-confirms-12-ddr5-memory-channels-on-genoa (primary) — 12-channel DDR5-4800 EPYC peak ~460.8 GB/s per socket (38.4 GB/s/channel), theoretical.
[23] LLM Inference Unveiled: Survey and Roofline Model Insights — https://arxiv.org/pdf/2402.16363 (primary) — Decode is memory-bandwidth-bound (low arithmetic intensity; re-streaming weights + KV per token).
