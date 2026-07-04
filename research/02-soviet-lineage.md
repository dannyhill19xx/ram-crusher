<!-- Generated from deep-research workflow. Adversarial verification: {'CONFIRMED': 12}. -->
# Soviet-Era Theory → Modern LLM Memory & Streaming: A Feasibility Note

**Scope.** A feasibility study on running long-context LLM inference on cheap, CPU-first hardware. This note maps seven Soviet-era mathematical/cybernetic results onto the memory- and streaming-mechanisms that make (or break) that feasibility, cites the original work plus the concrete modern mechanism for each, and then validates — rather than asserts — a synthesis thesis about the "memoryless-streaming" path. Currency note: modern mechanisms are checked against 2023–2026 primary sources; the historical results are 1930s–1980s and stable.

---

## 0. Why the hardware framing matters (the binding constraint)

CPU-first inference is **memory-bandwidth-bound**, not compute-bound. Autoregressive decode does low-arithmetic-intensity matrix-vector work, so throughput is gated by how fast state moves from DRAM/HBM to the compute units; empirically, achieved bandwidth utilisation even falls as peak bandwidth rises (an L4 hits ~81% of its memory floor while an H100 hits only ~27% on the same batch-1 decode cell) [22]. The DRAM gap is the whole story for cheap hardware:

| Memory tier | Typical bandwidth | Source |
|---|---|---|
| Dual-channel DDR5 (desktop) | ~80 GB/s | [21] |
| Single DDR5 DIMM (64-bit) | ~64–70 GB/s | [21] |
| Multi-channel server DDR5 | a few hundred GB/s | [21] |
| A100 HBM2e | ~2,000 GB/s | [21] |
| H100 HBM3 | ~3,350 GB/s | [21] |
| H200 HBM3e | ~4,800 GB/s | [21] |

The spread from system DDR5 to top HBM3e is ~40–90× [21]. Two costs scale with context length: (a) weights are re-read every token, and (b) the **KV cache grows linearly with sequence length** — roughly ~0.5 MB/token for Llama-2-7B, reaching ~16 GB at 32K, ~64 GB at 128K, and ~512 GB at 1M tokens for a 7B model, often exceeding the weights themselves [20]. Aggressive 3-bit KV quantisation (KVQuant) can push a single A100-80GB to 1M-token context (10M on 8 GPUs) at <0.1 perplexity degradation and ~1.7× kernel speedup [19]. **On a bandwidth-starved CPU box, anything that keeps per-token reads bounded and independent of context length is the decisive lever** — which is exactly what the streaming/state-space path promises. That is the feasibility question the mappings below illuminate.

---

## 1. Mapping table (with honesty rating)

| # | Soviet result (original) | Modern mechanism | Rigor of the analogy |
|---|---|---|---|
| 1 | Stratonovich — optimal nonlinear filtering (1959–60) [1]; Kalman–Bucy (1961) [2] | Sufficient-statistic state; SSMs (S4/Mamba/Mamba-2) [3][4] | **Strong** (structural + sufficient-statistic), with an optimality caveat |
| 2 | Markov property (Markov **Sr.**, chains 1906); normal algorithms (Markov **Jr.**, 1947/54) [5] | State-over-history (SSM/RNN); autoregressive rewriting | **Split**: Markov property→state is strong; normal-algorithms→decode is weak/rhetorical |
| 3 | Kolmogorov complexity (1965) → MDL (Rissanen 1978) [6][7] | Context/prompt-compression budget (LLMLingua) [15] | **Moderate**: perplexity = code length is real; uncomputability makes it a proxy |
| 4 | Kotelnikov sampling theorem (1933) [8] | "How little to retain" / sparse retention; SSM discretisation [3] | **Weak for tokens**; **narrowly rigorous** for continuous-time SSM discretisation |
| 5 | Lyapunov logical schemes (1958); Glushkov algorithmic algebras [9] | Formal control chains / agent orchestration graphs | **Moderate-weak**: structural correspondence, not lineage |
| 6 | Pospelov — situational control / semiotic networks (1970s–80s) [10] | Cross-session semantic memory (MemGPT, knowledge graphs) [16] | **Moderate**: genealogical/conceptual, not derivational |
| 7 | Pontryagin maximum principle (1956–61) [11]; Kantorovich LP (1939) [12] | Hot-set KV eviction (H2O, StreamingLLM) [13][14] | **Moderate**: problem-class fit is real; methods don't use the theorems |

---

## 2. The seven mappings in detail

### 2.1 Stratonovich → sufficient-statistic state (SSM & Kalman–Bucy lineage) — STRONG
**Original.** R. L. Stratonovich solved the *general nonlinear* filtering problem, deriving recursive equations for the a-posteriori density of a hidden state given noisy observations ("Conditional Markov Processes," *Teor. Veroyatnost. i Primenen.* 5(2), 1960; earlier 1959 work) [1]. Kushner (1962–67) formalised the stochastic PDE for the conditional density (Kushner–Stratonovich equation); Kalman & Bucy (1961) gave the linear-Gaussian special case with a Riccati covariance equation and the estimation↔control duality [1][2].

**Modern mapping.** A filter's state is a **sufficient statistic** of the observation history for predicting the future. Structured state-space models are literally the state-space recursion `x_t = A x_{t-1} + B u_t`, `y_t = C x_t`: Mamba maintains a fixed-size state and "unrolling the model autoregressively during inference requires only constant time per step since it does not require a cache of previous elements" (5× throughput vs Transformers, linear scaling to million-length sequences) [3]. Mamba-2 makes the SSM↔attention connection explicit via structured state-space duality (2–8× faster than Mamba), an homage to Katharopoulos et al.'s 2020 "Transformers are RNNs" linear-attention duality [4].

**Rigor verdict — strong, with one caveat.** The *state-space form* and the *sufficient-statistic* idea are a genuine, not rhetorical, correspondence: SSMs are the same object class Kalman–Bucy formalised. The caveat is **optimality**: Stratonovich/Kalman states are *optimal* estimators derived from an explicit noise model (Riccati equation); Mamba's state is *learned* and solves no filtering equation. Crucially, nonlinear filtering theory itself proves that **finite-dimensional (bounded-state) optimal filters exist only in special structural cases** (linear-Gaussian, Beneš, Daum); in general the optimal filter is infinite-dimensional. This is the deep result that predicts *when* a bounded SSM state can be a true sufficient statistic — and when it cannot (see synthesis).

### 2.2 Markov → state-over-history — SPLIT (one strong, one weak)
**Original — and a required correction.** The task labels this "A. A. Markov (Jr.)," but two different people are involved. The **Markov property / Markov chains** (future ⟂ past | present) are due to **A. A. Markov Sr.** (1856–1922, chains introduced 1906). **Normal algorithms** (finite *ordered* sets of string-rewriting substitution rules, applied leftmost-first until a terminal rule fires) are due to his son **A. A. Markov Jr.** (1903–1979), developed from 1947 and published in the 1954 monograph *Theory of Algorithms*; they are Turing-complete (the "Church–Turing–Markov" thesis) [5].

**Modern mapping.**
- *Markov property → state-over-history:* an SSM/RNN with a fixed state that screens off the past imposes exactly the Markov property on the latent state — future depends on history only through the current state. Mathematically exact for linear SSMs/HMMs [3].
- *Normal algorithms → autoregressive decoding:* the decode loop is a string→string transduction that repeatedly rewrites a growing token string, superficially like ordered rewriting.

**Rigor verdict — split.** Markov-property → bounded-state is **rigorous** (it is the definition of what an SSM state is, and it is precisely the property a full-attention Transformer *violates*, since attention reads all history — so this mapping backs the *streaming* path, not attention). Normal-algorithms → decoding is **weak/rhetorical**: LLM decoding is *probabilistic* sampling from a learned distribution, not a deterministic confluent rewriting system with an alphabet and ordered rules; the resemblance is at the "both transform strings" level only. **Flagged as weak.**

### 2.3 Kolmogorov complexity / MDL → context-compression budget — MODERATE
**Original.** A. N. Kolmogorov, "Three approaches to the quantitative definition of information," *Problems of Information Transmission* 1(1), 1965 — the algorithmic complexity `C(x)` = length of the shortest program producing `x` (independently Solomonoff 1964, Chaitin 1966) [6]. Rissanen's Minimum Description Length (1978) is the computable, statistically-founded approximation: pick the model giving the shortest two-part code `L(M)+L(D|M)`, with `−log P(x|M)` the data code length [7].

**Modern mapping.** A finite context window is a description-length budget; prompt/context compression spends it on the most informative tokens. LongLLMLingua uses (conditional) perplexity as a token-saliency score, achieving up to +21.4% task accuracy with ~4× fewer tokens, up to 94% cost reduction on LooGLE, and 1.4–2.6× latency speedups [15].

**Rigor verdict — moderate.** There is a *real* link: negative log-likelihood/perplexity **is** Shannon code length, so an LM-perplexity-based keep/drop rule genuinely optimises a description-length objective, in the MDL spirit. But (a) Kolmogorov complexity is **uncomputable**, so it can only ever be a conceptual ceiling, and (b) LLMLingua-style methods are heuristic saliency proxies, not a formal `L(M)+L(D|M)` minimisation. So: conceptually well-grounded, formally approximate.

### 2.4 Kotelnikov sampling theorem → "how little to retain" — WEAK (with a narrow rigorous instance)
**Original.** V. A. Kotelnikov (1933, "On the transmission capacity of the ether and cables") gave the first mathematically precise, communications-oriented statement of the sampling theorem: a bandlimited signal is exactly reconstructible from samples at ≥ twice its bandwidth (independently Whittaker, Nyquist 1928, Shannon 1949; hence WKS-theorem) [8].

**Modern mapping (as posed).** The intuition "keep only the minimum samples needed to reconstruct the signal" is invoked to justify token dropping / sparse retention / downsampling.

**Rigor verdict — weak / largely rhetorical.** The sampling theorem's guarantee rests on a **bandlimit** assumption for continuous signals. Token/text sequences are discrete and have **no bandlimit**, so there is no "Nyquist rate for language" and no reconstruction guarantee from sparse token retention. Sparse-attention and eviction methods are *not* justified by Kotelnikov. **Flagged as the weakest headline mapping.** The one *narrowly rigorous* instance: S4/Mamba discretise a genuine **continuous-time** state-space system `ẋ = Ax + Bu` with a learned timestep Δ — that discretisation *is* literally a sampling operation on a continuous system [3]. So sampling theory applies to the SSM's internal continuous-time formulation, not to the "retain fewer tokens" claim.

### 2.5 Lyapunov / Glushkov → formal control chains — MODERATE-WEAK
**Original.** A. A. Lyapunov, "On logical schemes of programs" (*Problems of Cybernetics* 1, 1958; presented 1956) formalised programs as sequences of *operators* punctuated by *logical conditions* (the operator method; extended by Yanov's scheme-transformation theory, 1958). V. M. Glushkov's *systems of algorithmic algebras* (SAA) recast these as an algebra whose signature combines operator and predicate constructs (Glushkov–Tseitlin–Yushchenko, *Algebra, Languages, Programming*, 1978) [9].

**Modern mapping.** Agent/LLM orchestration as explicit control-flow graphs — operator nodes (LLM/tool calls) plus predicate branches (routing/conditions) — as in chain/graph frameworks.

**Rigor verdict — moderate-weak.** The correspondence is **structural**: any agent control chain (sequence + branch + loop over operators guarded by predicates) is expressible in Lyapunov/Glushkov schemes — but that is because these formalisms are Turing-complete and describe *all* structured control flow, so the fit is unsurprising and carries no special predictive content. There is **no derivational lineage** from SAA to modern agent frameworks. Useful as a formal vocabulary for reasoning about control chains; **rhetorical if presented as ancestry.**

### 2.6 Pospelov → cross-session semantic memory — MODERATE
**Original.** D. A. Pospelov's *situational control* (Большие системы: ситуационное управление, 1975) and *semiotic / logico-linguistic models* targeted "large complex open systems" (ports, cities, ecosystems) not reducible to formal optimisation, using discrete situational networks and a situational-control language grounded semantically (his programme became "applied semiotics") [10].

**Modern mapping.** Cross-session semantic memory for agents: MemGPT's OS-inspired tiered virtual context (main/recall/archival) with function-call paging between fast and slow memory, evaluated on multi-session chat and deep memory retrieval [16]; and knowledge-graph / semantic-network memory more broadly.

**Rigor verdict — moderate.** Genuinely genealogical: Pospelov's semantic/situational networks are recognisable precursors of graph-structured agent memory, and both frame the problem as maintaining a *semantic state of situations* for control across time. But the correspondence is **conceptual, not mechanical** — MemGPT uses vector retrieval and paging, not logico-linguistic inference, and does not derive from Pospelov. Honest framing: parallel intellectual ancestry, revived idea, different machinery.

### 2.7 Pontryagin / Kantorovich → hot-set eviction policy — MODERATE
**Original.** L. S. Pontryagin (with Boltyanskii, Gamkrelidze, Mishchenko) — the maximum principle for optimal control (1956 formulation; full theory 1961), a necessary condition for optimal continuous-time trajectories, motivated by aerospace/pursuit problems [11]. L. V. Kantorovich — linear programming for optimal *resource allocation* (1939), for which he shared the 1975 Nobel Prize in Economics [12].

**Modern mapping.** KV-cache eviction as optimal allocation of scarce cache slots over time: H2O formulates eviction as a **dynamic submodular problem** with a proven approximation guarantee, keeping "heavy-hitter" tokens (attention scores follow a power law; ~5% of the cache suffices, up to 20× reduction; up to 29× throughput and 1.9× latency gains with 20% heavy-hitters) [13]; StreamingLLM keeps attention-sink tokens plus a sliding window for effectively unbounded streaming [14].

**Rigor verdict — moderate.** The **problem class** is exactly right — eviction is a scarce-resource-allocation / optimal-control problem, the family Kantorovich (allocation) and Pontryagin (dynamic control) founded, and Kantorovich's LP framing is arguably the *better* fit for discrete slot allocation than Pontryagin's continuous-time principle. But the **methods used are not those theorems**: H2O uses greedy submodular optimisation, StreamingLLM a fixed positional heuristic; neither invokes the maximum principle or solves an LP. Rigorous at the problem-statement level, rhetorical at the method level.

---

## 3. Synthesis thesis — validated, not asserted

**Claim under test:** *the memoryless-streaming path (bounded-state SSM / linear-attention, plus eviction) has genuine theoretical backing as an answer to BOTH (A) memory cost AND (B) hallucination.*

**Verdict: TRUE for (A), and largely FALSE/UNSUPPORTED for (B). Bundling them is a category error.**

### (A) Memory cost — strong backing.
This leg is real and directly relevant to cheap CPU hardware. A bounded-state model reads a **fixed-size state per token, independent of context length**, giving O(1) memory per step and O(L) total, versus the KV cache's linear growth (into hundreds of GB at 1M tokens) and attention's O(L²) [3][20]. Because CPU decode is bandwidth-bound and the DDR5→HBM gap is ~40–90× [21][22], removing the ever-growing per-token read is exactly the lever that makes long context feasible on cheap hardware. The Stratonovich/Kalman-Bucy sufficient-statistic framing (§2.1) gives this a principled foundation: *if* the task's relevant history compresses into a fixed-dimensional statistic, bounded state is not just cheap but sufficient. Eviction methods (§2.7) are the pragmatic middle path when it does not. **This leg is well-supported.**

### (B) Hallucination — weak-to-absent backing; partly backwards.
Three independent reasons the "streaming also cures hallucination" claim fails:

1. **Architecture-independence of hallucination.** Xu, Jain & Kankanhalli prove, via learning theory, that hallucination is inevitable for *any* computable LLM "regardless of model architecture, learning algorithms, prompting techniques, or training data" [17]. A streaming architecture is still a computable LLM, so it inherits the bound. Streaming changes the *cost curve*, not the *truthfulness floor*.

2. **Lossy state can make a class of hallucinations worse.** Bounded state is a genuine sufficient statistic only for restricted (effectively finite-state / compressible) processes — the same lesson as finite-dimensional optimal filters existing only in special cases (§2.1). For exact long-range recall/copying, no finite state suffices, and this is observed empirically: Mamba/SSMs have documented limitations on COPY and chain-of-thought reasoning relative to attention [23]. Forgetting details you can no longer attend to is a *source* of confabulation, not a cure.

3. **The real anti-hallucination lever is grounding, which is orthogonal — and additive to memory.** Retrieval-augmented generation measurably reduces hallucination by grounding output in external knowledge (though its benefit is critically dependent on retrieval quality, and it cannot reach zero) [18]. RAG and cross-session semantic memory (§2.6) *add* an external memory tier [16]; they do not "stream memorylessly." So the honest architecture for hallucination is **more, better-structured memory**, not its removal.

**Synthesised position.** The memoryless-streaming path is a well-founded answer to **memory cost** on bandwidth-limited CPU hardware, resting on the rigorous Stratonovich/Kalman sufficient-statistic lineage (§2.1) and the Markov-property state abstraction (§2.2). It is **not** a theoretically-backed answer to **hallucination**: the inevitability result caps all architectures [17], lossy compression tends to *worsen* recall-type errors [23], and the demonstrated mitigation (grounding/RAG) is an *addition* of memory orthogonal to streaming [18]. The strongest real system is therefore a **hybrid**: a bounded-state / evicting core for cheap long-horizon decode (mappings 1, 2, 7) wrapped in a grounded external semantic memory for factuality (mappings 3, 6) — not a single memoryless stream doing double duty.

---

## 4. Honesty ledger

- **Mathematically rigorous mappings:** Stratonovich/Kalman-Bucy → sufficient-statistic SSM state (§2.1); Markov *property* → bounded latent state (§2.2, first half). These are structural identities, not metaphors.
- **Moderate (real link, approximate/heuristic in practice):** Kolmogorov/MDL → compression budget (§2.3, perplexity = code length is exact; the rest is proxy); Pontryagin/Kantorovich → eviction (§2.7, correct problem class, wrong-theorem methods); Pospelov → semantic memory (§2.6, genealogical not mechanical).
- **Weak / rhetorical (flagged):** Kotelnikov sampling → "retain fewer tokens" (§2.4) — no bandlimit, no guarantee; only the SSM continuous-time discretisation is a true sampling instance. Normal algorithms → probabilistic decoding (§2.2, second half). Lyapunov/Glushkov → agent chains as *ancestry* (§2.5) — a structural fit that any Turing-complete control formalism would satisfy.
- **Named-attribution error to avoid:** the Markov *property* is A. A. Markov **Sr.**; *normal algorithms* are A. A. Markov **Jr.** — do not fuse them under one person [5].

## 5. Contested / unknown
- **Contested:** whether hybrid attention+SSM stacks close the SSM recall gap "for free" — actively researched, not settled (COPY/CoT limitations documented [23]; hybrids proposed but benchmark-dependent). Also contested: how close achievable CPU bandwidth utilisation gets to the analytic floor in practice [22].
- **Unknown / not established by primary sources here:** any *quantitative* claim that bounded-state streaming reduces hallucination rates; I found no primary result supporting it, and the inevitability theorem argues against a clean win [17]. The per-token KV-size figures in §0 are widely-cited engineering estimates from secondary write-ups [20], not a peer-reviewed measurement paper — treat as order-of-magnitude.

---

## Sources (this note)

[1] R. L. Stratonovich, 'Conditional Markov Processes,' Teor. Veroyatnost. i Primenen. 5:2 (1960), 172-195 — https://www.mathnet.ru/eng/tvp4824 (primary) — Original Stratonovich 1960 nonlinear filtering paper; sufficient-statistic/conditional-density lineage (mapping 1)
[2] Kalman, R. E. & Bucy, R. S., 'New Results in Linear Filtering and Prediction Theory,' ASME J. Basic Eng. 83(1):95-108 (1961) — https://asmedigitalcollection.asme.org/fluidsengineering/article/83/1/95/426820/New-Results-in-Linear-Filtering-and-Prediction (primary) — Kalman-Bucy linear-Gaussian filter, Riccati variance equation, estimation-control duality (mapping 1)
[3] Gu & Dao, 'Mamba: Linear-Time Sequence Modeling with Selective State Spaces,' arXiv:2312.00752 — https://arxiv.org/abs/2312.00752 (primary) — SSM constant-time-per-step inference with no cache, 5x throughput, million-length scaling, continuous-time discretisation (mappings 1, 2, 4; synthesis A)
[4] Dao & Gu, 'Transformers are SSMs: Structured State Space Duality,' arXiv:2405.21060 — https://arxiv.org/abs/2405.21060 (primary) — Mamba-2 SSD, 2-8x speedup, explicit SSM/linear-attention duality, homage to Katharopoulos 2020 (mapping 1)
[5] 'Normal algorithm,' Encyclopedia of Mathematics — https://encyclopediaofmath.org/wiki/Normal_algorithm (primary) — Markov Jr. normal algorithms as ordered string rewriting, Turing-complete; Markov Sr. vs Jr. distinction (mapping 2)
[6] Ferbus-Grigorieff, 'Kolmogorov Complexity in Perspective' (incl. Kolmogorov 1965 'Three Approaches') — https://www.irif.fr/~seg/_2014KolmogorovComplexity/Ferbus_Grigorieff_2014_KolmogorovComplexityInPrespective.pdf (primary) — Kolmogorov complexity definition and 1965 three-approaches origin (mapping 3)
[7] Grunwald & Roos, 'Minimum Description Length Revisited,' arXiv:1908.08484 — https://arxiv.org/pdf/1908.08484 (primary) — Rissanen 1978 MDL as computable approximation of Kolmogorov complexity; two-part code L(M)+L(D|M), -log P(x|M) as code length (mapping 3)
[8] Nyquist-Shannon sampling theorem (history incl. Kotelnikov 1933) — https://en.wikipedia.org/wiki/Nyquist%E2%80%93Shannon_sampling_theorem (secondary) — Kotelnikov 1933 sampling theorem, bandlimit assumption, WKS priority (mapping 4)
[9] 'Issues of algorithmics and Glushkov's systems of algorithmic algebras,' Cybernetics and Systems Analysis (Springer) — https://link.springer.com/article/10.1007/BF02666997 (primary) — Lyapunov logical schemes (1958), Yanov, Glushkov SAA operator/predicate algebra lineage (mapping 5)
[10] 'The Soviet scientific programme on AI: if a machine cannot think, can it control?' BJHS Themes, Cambridge (2023) — https://www.cambridge.org/core/journals/bjhs-themes/article/soviet-scientific-programme-on-ai-if-a-machine-cannot-think-can-it-control/7AE044640F3DFC3FC4A18A37036CD808 (primary) — Pospelov situational control, semiotic/logico-linguistic models, discrete situational networks (mapping 6)
[11] 'Sixty Years of the Maximum Principle in Optimal Control,' Symmetry 16(10):1398 (MDPI, 2024) — https://www.mdpi.com/2073-8994/16/10/1398 (primary) — Pontryagin maximum principle 1956 formulation / 1961 full theory, optimal control problem class (mapping 7)
[12] 'Soviet Mathematics and Economic Theory in the Past Century: An Historical Reappraisal,' arXiv:2407.14315 — https://arxiv.org/pdf/2407.14315 (primary) — Kantorovich 1939 linear programming for optimal resource allocation, 1975 Nobel Prize (mapping 7)
[13] Zhang et al., 'H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs,' arXiv:2306.14048 / NeurIPS 2023 — https://arxiv.org/pdf/2306.14048 (primary) — KV eviction as dynamic submodular problem with guarantee; power-law attention, 5% cache sufficient, up to 20x reduction, 29x throughput, 1.9x latency (mapping 7)
[14] Xiao et al., 'Efficient Streaming Language Models with Attention Sinks,' arXiv:2309.17453 / ICLR 2024 — https://arxiv.org/abs/2309.17453 (primary) — StreamingLLM attention sinks + sliding window for unbounded streaming (mapping 7)
[15] Jiang et al., 'LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression,' arXiv:2310.06839 / ACL 2024 — https://arxiv.org/abs/2310.06839 (primary) — Prompt compression as description-length budget; +21.4% accuracy, 4x fewer tokens, 94% cost reduction, 1.4-2.6x latency (mapping 3)
[16] Packer et al., 'MemGPT: Towards LLMs as Operating Systems,' arXiv:2310.08560 — https://arxiv.org/abs/2310.08560 (primary) — Tiered virtual-context memory hierarchy, cross-session/long-term memory via paging (mapping 6; synthesis B)
[17] Xu, Jain & Kankanhalli, 'Hallucination is Inevitable: An Innate Limitation of Large Language Models,' arXiv:2401.11817 — https://arxiv.org/abs/2401.11817 (primary) — Architecture-independent inevitability of hallucination via learning theory (synthesis B)
[18] Ayala & Bechard, 'Reducing hallucination in structured outputs via Retrieval-Augmented Generation,' NAACL 2024, arXiv:2404.08189 — https://arxiv.org/abs/2404.08189 (primary) — RAG grounding reduces hallucination but depends on retrieval quality (synthesis B)
[19] Hooper et al., 'KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization,' arXiv:2401.18079 — https://arxiv.org/pdf/2401.18079 (primary) — 3-bit KV quantisation, 1M context single A100-80GB / 10M on 8 GPUs, <0.1 ppl degradation, 1.7x speedup (section 0)
[20] Raschka, 'Why is the KV cache such a big memory bottleneck at long context lengths?' (FAQ) — https://sebastianraschka.com/faq/docs/kv-cache-long-context-bottleneck.html (secondary) — Linear KV-cache growth and per-token/size estimates (0.5 MB/token; 16/64/512 GB at 32K/128K/1M) (section 0) - engineering estimate
[21] Hardware Corner, 'Memory Bandwidth: How Does It Boost Tokens per Second in Local LLM Inference?' — https://www.hardware-corner.net/memory-bandwidth-llm-speed/ (secondary) — DDR5 ~80 GB/s dual-channel, ~64-70 GB/s DIMM, A100 ~2TB/s, H100 ~3.35TB/s, H200 ~4.8TB/s, 40-90x gap (section 0)
[22] 'Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode,' arXiv:2605.30571 — https://arxiv.org/html/2605.30571 (primary) — Decode is memory-bound; achieved bandwidth fraction falls as peak rises (L4 ~81%, H100 ~27%) (section 0)
[23] 'Exploring the Limitations of Mamba in COPY and CoT Reasoning,' arXiv:2410.03810 — https://arxiv.org/pdf/2410.03810 (primary) — SSMs underperform on exact recall/copy and chain-of-thought vs attention (synthesis B, point 2)
