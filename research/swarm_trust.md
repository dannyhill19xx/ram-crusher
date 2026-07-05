## Trust & result-verification for an untrusted retrieval swarm

**Scope.** RAM Crusher fans a query out to cheap, untrusted, churning peers (`ramcrusher/net.py::DistributedStore.retrieve_scored`), each holding a shard placed by a consistent-hash ring (`ramcrusher/swarm.py`), merges scored hits, and feeds top-k to an LLM. Today a peer's returned `{text, score}` is trusted **verbatim** — there is no integrity, authenticity, or honesty check. This note surveys the standard trust mechanisms against *your* task and gives a stdlib-buildable recommendation.

### The threat model, made precise for retrieval

Retrieval is not arbitrary compute — that changes what's cheap to verify. Split the peer's job into three attack surfaces:

1. **Payload authenticity** — did the peer return a *genuine corpus chunk*, or fabricated / poisoned text? (Prompt-injection into the LLM lives here.)
2. **Result honesty/completeness** — did it return its *actual best* top-k, or withhold the good chunk, return junk, or inflate/deflate scores (to save compute or to bias the answer)?
3. **Availability** — did it answer at all? (Churn.)

Surface 3 is already handled (dead-peer skip + replication + merge-dedup, per `SWARM.md §5`). Surface 1 is *cheaply* verifiable for retrieval and the generic-compute literature largely ignores this shortcut (see "Content-addressing" below). Surface 2 is the genuinely hard part and is where BOINC/Sarmenta/Petals apply. No mechanism here defends **query privacy** (a peer must read the query to retrieve) or **Sybil** (cheap identities) for free.

---

### A. Redundant execution + quorum / majority voting (BOINC)

**What it does.** BOINC's founding principle is that *everything outside the project server is unreliable, even maliciously so* ([Anderson, BOINC platform paper](https://boinc.berkeley.edu/boinc_a_platform_for_volunteer_computing.pdf)). It runs each work unit on `target_nresults` independent hosts, waits for a `min_quorum`, and an application-supplied comparator picks a *canonical* result; the scheduler guarantees two instances of a job never go to the same participant ([JobReplication wiki](https://github.com/BOINC/boinc/wiki/JobReplication)).

**Threat stopped.** Independent random errors and *non-colluding* liars: majority-of-R voting drives residual error down fast. With per-node wrong-probability `p` and R=3, a wrong majority needs ≥2 wrong = `3p²(1−p)+p³` — so `p=0.10 → ~2.8%`, `p=0.20 → ~10.4%`. Redundancy reduces error roughly exponentially in R ([Sarmenta 2002](https://www.sciencedirect.com/science/article/abs/pii/S0167739X01000772)).

**Threat NOT stopped.** (i) **Collusion** — if ≥⌈R/2⌉ replicas of a shard agree on the same wrong answer, the vote certifies the lie; classical BFT tolerates only `f < n/3` Byzantine nodes. (ii) **Single-replica shards** — a key owned by exactly one live node has no one to vote against it (your ring's `replicas(key, R)` caps at node count). (iii) **Ranking subjectivity** — two honest replicas can legitimately return different top-k (different local scorers), so "disagreement ≠ fault."

**Cost.** "Basic replication reduces effective capacity by ≥2×… at least 50% of CPU time spent checking validity" ([BOINC AdaptiveReplication](https://boinc.berkeley.edu/trac/wiki/AdaptiveReplication)). For a *retrieval* swarm the cost is a network fan-out multiplier, not FLOPs — and you already replicate for churn (R=2), so quorum is nearly free to add.

**Practical for us?** **Yes, partially** — you already place replicas and merge-dedup; adding cross-replica *agreement checks* (surface 2) is incremental. But quorum alone can't cover single-replica shards or collusion.

### B. Spot-checking + credibility / reputation (Sarmenta; BOINC adaptive replication; Petals validators)

**What it does.** Instead of replicating *every* job, inject occasional **known-answer probe tasks** indistinguishable from real work; blacklist any worker that fails a probe. Sarmenta showed spot-checking reduces error *linearly with the work done* at only a small time overhead, and that combined with backtracking it "maintained error rates of a few percent even when over half the volunteers were saboteurs"; his **credibility-based fault tolerance** assigns each worker/result a probability-of-correctness and only re-runs work that isn't yet credible enough — "error rates several orders of magnitude smaller than voting for the same slowdown" ([Sarmenta 2002](https://www.sciencedirect.com/science/article/abs/pii/S0167739X01000772); [MIT PhD thesis 2001](https://people.csail.mit.edu/lfgs/bayanihan/papers/sarmenta-phd-mit2001.pdf)).

BOINC's **adaptive replication** operationalizes this: it tracks per-`(host, app-version)` consecutive-valid-results `CV`; below a threshold (default ~10) it distrusts and replicates; above it, jobs run *unreplicated* with only occasional random re-checks — pushing overhead from ~2× down toward ~5–10% ([AdaptiveReplication](https://boinc.berkeley.edu/trac/wiki/AdaptiveReplication)). Petals' internet paper uses the *same* idea: "validator peers periodically test servers with random requests … difficult to distinguish from requests of typical users … and ban them if they respond with incorrect outputs" ([Borzunov et al. 2023, App. H](https://ar5iv.labs.arxiv.org/abs/2312.08361)).

**Threat stopped.** Persistent liars and lazy/withholding nodes — *cheaply and continuously*, including on single-replica shards (a probe needs no replica). Reputation lets you *lower* replication for proven-good nodes (adaptive replication) to reclaim the 2× cost.

**Threat NOT stopped.** (i) **Selective honesty** if probes are distinguishable — a node can answer probes correctly and cheat real queries; probe indistinguishability is the whole game and is imperfect ("still leaves a chance of receiving wrong outputs" — Petals). (ii) **Collusion / Sybil** — colluders can vouch for each other; basic reputation is gameable, which is why collusion-resistant variants exist ([Vernotte/Sarmenta collusion work](https://www.researchgate.net/publication/221648409_Collusion-Resistant_Sabotage-Tolerance_Mechanisms_for_Volunteer_Computing_Systems)). Detection is **reactive**, not preventive — a fresh identity gets a free shot before it's caught.

**Cost.** Very low: a few % extra queries + a small per-peer counter. **Practical for us? Yes — highest value-per-effort**, because retrieval gives you *free ground truth*: the coordinator holds reference copies of some shards and knows their correct top-k for planted "needle" queries.

### C. TEEs (Intel SGX / AMD SEV-SNP) + remote attestation

**What it does.** Runs the peer's retrieval code inside a hardware-isolated enclave that *attests* (via a measured hash, `MRENCLAVE`) it's running unmodified genuine code on genuine hardware, protecting confidentiality/integrity even from a malicious OS/hypervisor ([TEE-KV survey, arXiv:2501.03118](https://arxiv.org/pdf/2501.03118)).

**Threat stopped.** In principle *all* of surfaces 1–2 **and** query privacy at once: the peer can't see the query, can't fabricate results, can't run modified code. This is strictly more than voting/spot-checking give.

**Threat NOT stopped / cost.** (i) **Hardware requirement** — SGX/SEV are absent or inconsistent across cheap heterogeneous consumer boxes; enclave memory (EPC) is small and per-access latency is nontrivial. (ii) **A steady stream of side-channels defeats the guarantee** — MicroScope, ÆPIC Leak, and the 2024–25 **Tee.Fail** DDR5 attack all break enclave confidentiality, prompting the standing advice to "treat a TEE as an isolation layer, not a vault" ([Tee.Fail 2024/25](https://tee.fail/files/paper.pdf); [linuxsecurity.com writeup](https://linuxsecurity.com/features/tee-fail-attack-linux-security)). (iii) Attestation flows are vendor-fragmented. **Practical for us? No** — it's a hard hardware dependency incompatible with "cheap untrusted consumer nodes," and the trust it buys is repeatedly eroded. Revisit only if the swarm ever runs on attested cloud confidential-VMs.

### D. Verifiable computation / ZK proofs (zkML)

**What it does.** The prover returns `y = F(x)` *plus a succinct proof* that F was executed correctly, verifiable far more cheaply than recomputing F — the [Gennaro–Gentry–Parno](https://www.semanticscholar.org/paper/Non-interactive-Verifiable-Computing:-Outsourcing-Gennaro-Gentry/9da2bf868e73cb340dff83d24503217562aef0a7) formalization, now instantiated for ML as **zkML** (EZKL, zkLLM).

**Threat stopped.** Surface 2 with a *cryptographic* guarantee (no trust, no replication) — verification is milliseconds and proofs are KB-scale ([zkML survey, arXiv:2502.18535](https://arxiv.org/html/2502.18535v1)).

**Threat NOT stopped / cost.** The prover cost is ruinous: generic zkVMs carry **10⁵–10⁶× overhead**; converting float ops to finite-field circuits inflates work by a **10³–10⁴×** factor, and even the specialized 2024 [zkLLM (CCS '24)](https://hongyanz.github.io/publications/CCS_zkLLM.pdf) — a ~50× speedup — only reaches ~13B-parameter models. Proving frontier-scale inference remains impractical. It also proves *"this circuit ran on this input,"* not *"this is the right chunk in the corpus"* — so it doesn't even target surface 1. **Practical for us? No** — asking a cheap node to spend 10³–10⁶× its retrieval cost to prove a top-k lookup is absurd. Defer indefinitely.

### E. What Petals & Hivemind/SWARM *actually* do about bad peers

- **Petals v1 (arXiv:2209.01188)** explicitly assumed servers are *"trusted to process the client's data"* — i.e., **no malicious-peer defense at all** ([abs/2209.01188](https://arxiv.org/abs/2209.01188)). Its fault tolerance is about *crashes/churn* (reroute to another server holding the layers), not lies.
- **Petals-over-internet (arXiv:2312.08361)** adds only the *proposal* (App. H) of **validator peers** issuing indistinguishable probes + **client-side redundancy across disjoint server chains**, explicitly conceding detection is reactive and "still leaves a chance of receiving wrong outputs" ([ar5iv](https://ar5iv.labs.arxiv.org/abs/2312.08361)). So it's spot-checking (B) + optional voting (A), not a hard guarantee.
- **Hivemind / SWARM parallelism (arXiv:2301.11913)** targets *failures*, not *malice*: it keeps training going "as long as ≥1 active participant per stage," prioritizing stable low-latency peers and rebalancing — **no Byzantine defense** ([SWARM HTML](https://arxiv.org/html/2301.11913)). Byzantine-robustness in that stack is *bolted on afterward* by separate work: e.g., **SENTINEL** repurposes SWARM's coordinator/trainer nodes as verifiers of worker activations, and **FortyTwo** applies BFT + reputation-weighted consensus to swarm inference — both recent (2025–26) and both essentially "trusted verifier nodes + voting/reputation," i.e., variants of A+B ([BFT-in-DML survey, arXiv:2205.02572](https://arxiv.org/pdf/2205.02572)).

**Takeaway:** the production volunteer-compute systems converge on the *cheap* mechanisms (redundancy + spot-checking + reputation), keep a *trusted coordinator/validator*, and openly accept residual error. They do **not** use TEEs or ZK. Your architecture (trusted coordinator, untrusted peers) matches theirs exactly.

---

### The retrieval-specific shortcut the generic literature skips: content-addressing

Because your peers return *corpus content*, not opaque compute, **payload authenticity (surface 1) is verifiable without any redundancy**. At ingest, the coordinator builds a Merkle tree over canonical chunks (stdlib `hashlib` sha256) and keeps the root. A peer returns `{chunk_id, text, score, merkle_path}`; the coordinator recomputes `sha256(text)` and checks the O(log n) path to the known root. A fabricated or poisoned chunk fails instantly — this **kills prompt-injection via bogus chunks and payload tampering for the entire committed corpus, at ~one hash per hit, no extra fan-out.** This is strictly cheaper and stronger than BOINC-style redundant execution for surface 1, and it works even on single-replica shards. Its limit: it only covers content the coordinator *committed at ingest* — user-contributed shards the coordinator never authored can't be pre-committed and fall back to voting/spot-checking.

---

### Honest residual risks (what nothing above fixes cheaply)

- **Ranking honesty on monopoly shards.** A shard held by one node (or one Sybil cluster) can be silently under-served (withhold the best chunk) — content-addressing proves what's returned is *authentic*, not that the *best* chunk wasn't hidden. Only probes with known expected top-k catch this, and only for probe-able queries.
- **Collusion & Sybil.** Cheap identities let an attacker own multiple "distinct" replicas of a shard or vouch for itself, defeating both quorum (breaks `f<n/3`) and reputation. Real fixes need admission cost / stake / PoW-gated identity — out of stdlib scope.
- **Query privacy.** Fan-out reveals the query to every peer; TLS (`ssl`, needs certs/PKI beyond loopback) stops *eavesdroppers* but not the peer itself. Only a TEE or PIR/HE would hide the query from the peer, and both are impractical here.
- **Public verifiability of "who said what."** stdlib gives you `hmac` (symmetric — coordinator can verify a peer signed a response, good for accountability) but **not** Ed25519 public-key signatures; third-party-verifiable signatures need the `cryptography` package (a real dependency).
- **Reactive, not preventive.** Spot-checking/reputation always give a fresh liar one free shot before blacklisting; a burst attack can land poisoned context in the LLM before detection.

---

## Recommendation

Build a three-layer defense, all stdlib, ordered by value-per-effort; defer TEE and zkML entirely.

BUILD NOW (stdlib only):
1) Content-addressed shards (biggest win, ~free). At ingest, Merkle-commit the canonical corpus with hashlib.sha256 and keep the root in the coordinator. Extend the peer response in ramcrusher/net.py from {text,score,source} to {chunk_id, text, score, merkle_path}; in DistributedStore.retrieve_scored, verify sha256(text) against the committed leaf/root (O(log n) hashes) and DROP any hit that fails. This kills fabricated/poisoned chunks and prompt-injection for the whole committed corpus, works on single-replica shards, and adds no fan-out. (Fallback to layers 2-3 only for user-contributed shards you couldn't commit.)
2) Spot-checking + credibility (best coverage for the hard case: withholding/ranking lies). Exploit that the coordinator can hold reference copies of some shards and thus knows the correct top-k for planted needle queries. Periodically inject probe queries indistinguishable from real ones; maintain a per-peer consecutive-valid counter (BOINC adaptive-replication style); blacklist peers that fail a probe. Use credibility to set replication adaptively: proven-good peers drop to R=1 (reclaim the ~2x cost), unproven/suspect peers stay replicated. This is exactly what Petals validators and BOINC adaptive replication do.
3) Quorum on already-replicated shards (incremental). You already place R>=2 replicas (swarm.py) and dedup-merge. Add cross-replica agreement: when >=2 replicas return for a shard, flag divergence (missing chunk / large score gap) and feed it into the layer-2 reputation counter rather than silently taking the max. Sign each response with hmac + a per-peer key for accountability (catch-and-attribute).

DEFER:
- TEE/attestation: hard hardware dep absent on cheap nodes and broken by side-channels (Tee.Fail); revisit only if peers ever run as attested cloud confidential-VMs.
- zkML/verifiable compute: 10^3-10^6x prover overhead; never worth it for a top-k lookup.
- Beyond loopback you will need real deps you cannot avoid: ssl/TLS + PKI for confidentiality/eavesdropping on the WAN, and (optionally) the cryptography package for Ed25519 if you want publicly verifiable signed results instead of coordinator-only hmac.

Accept these residual risks explicitly in SWARM.md: ranking-honesty on monopoly/single-replica shards (only probes catch it), collusion/Sybil (cheap identities defeat quorum and reputation without admission cost/stake), query privacy (peers must read the query; TLS hides it only from eavesdroppers), and the reactive nature of spot-checking (a fresh liar gets one free shot before blacklisting).

## ⚠️ Verification corrections

- **[REVISED]** 7. TEEs (SGX/SEV-SNP) with attestation could stop fabrication, tampering AND hide the query at once, but need hardware absent on cheap consumer nodes and are repeatedly broken by side-channels including the 2024-25 TEE.Fail DDR5 attack, so vendors advise treating a TEE as an isolation layer, not a vault.
  - The security conclusion is sound but two specifics are off. (1) TEE.Fail is NOT a side-channel: it is a physical DDR5 memory-bus INTERPOSITION attack (a sub-$1,000 interposer + logic analyzer) that recovers PCK/attestation keys and forges SGX/TDX/SEV-SNP attestations, disclosed in 2025 (not 2024-25); it builds on Battering RAM and WireTap. SGX has separately been broken by genuine microarchitectural side-channels (Foreshadow, Plundervolt, LVI, AEPIC, SGAxe), so 'repeatedly broken by side-channels' is true but TEE.Fail belongs to the physical-attack class, not that class. (2) Crucially, this strengthens rather than weakens the argument: in a volunteer swarm the malicious node operator HAS physical access, so the physical attacks Intel/AMD explicitly place 'out of scope' (both advise separately ensuring physical server security - the 'isolation not vault' framing is accurate) directly apply. Hardware point holds: SGX is deprecated on consumer CPUs; TDX/SEV-SNP are server-grade (Xeon/EPYC), absent on cheap heterogeneous nodes.
- **[REVISED]** 9. Payload authenticity (surface 1, incl. prompt-injection via bogus chunks) is verifiable with a Merkle commitment built at ingest via stdlib hashlib at ~one hash per hit, no extra fan-out, even on single-replica shards - which the verifiable-compute literature does not exploit.
  - A hash/Merkle commitment does verify content INTEGRITY/MEMBERSHIP (a returned chunk is unmodified and was in the ingested corpus) cheaply and without fan-out - that part is real. But the claim overreaches on three counts. (1) It does NOT verify RETRIEVAL CORRECTNESS: a malicious single-replica peer can return authentic, committed-but-irrelevant chunks, or silently OMIT the truly best-matching chunk; membership proves a chunk is in the corpus, not that it is the right chunk for the query, so the ranking/selection compute stays unverified. (2) It does NOT stop prompt-injection 'via bogus chunks' when the corpus is POISONED AT INGEST - a bogus chunk present at ingest is committed into the tree and passes verification; the commitment only blocks a serving peer from swapping in content that was never ingested. (3) 'one hash per hit' is imprecise: a Merkle inclusion proof costs O(log n) hashes to verify (one hash per hit only if you ship the full per-leaf hash manifest, which is not a Merkle proof). Finally, the novelty claim is wrong: Merkle-proof data authenticity is a staple of authenticated data structures, verifiable/outsourced databases, content-addressable storage (IPFS), and Certificate Transparency - the literature exploits it heavily.
- **[REVISED]** 10. Python stdlib provides hmac (coordinator-verifiable) but NOT Ed25519, so third-party-verifiable signed results, AND TLS with real PKI beyond loopback, require dependencies outside stdlib.
  - The crypto half is correct: stdlib has hmac; it has NO Ed25519 (no asymmetric-signing API anywhere in the stdlib), so third-party-verifiable public-key signed results do require an external library such as pyca/cryptography. But the TLS clause is wrong: Python's stdlib ssl module (a wrapper over the bundled OpenSSL) performs full TLS with real X.509/PKI certificate-chain verification against trusted root CAs, client- and server-side (ssl.create_default_context() loads the system trust store; failures surface as CERTIFICATE_VERIFY_FAILED). So TLS with real PKI beyond loopback does NOT require a non-stdlib dependency. What genuinely needs external tooling is key/CSR/certificate GENERATION (pyca/cryptography or the openssl CLI) and, operationally, obtaining a CA-issued cert - not the TLS+PKI verification code path itself.

## Sources
- BOINC JobReplication wiki (target_nresults, min_quorum, canonical result, non-repeat scheduling) — https://github.com/BOINC/boinc/wiki/JobReplication
- BOINC AdaptiveReplication wiki (consecutive-valid counter, ~10 threshold, ~2x -> 5-10% overhead) — https://boinc.berkeley.edu/trac/wiki/AdaptiveReplication
- Anderson, BOINC: A Platform for Volunteer Computing (design assumes everything untrusted) — https://boinc.berkeley.edu/boinc_a_platform_for_volunteer_computing.pdf
- Sarmenta, Sabotage-tolerance mechanisms for volunteer computing systems (FGCS 2002) - voting, spot-checking, credibility — https://www.sciencedirect.com/science/article/abs/pii/S0167739X01000772
- Sarmenta, Volunteer Computing (MIT PhD thesis 2001) - full credibility-based fault-tolerance analysis — https://people.csail.mit.edu/lfgs/bayanihan/papers/sarmenta-phd-mit2001.pdf
- Collusion-Resistant Sabotage-Tolerance Mechanisms for Volunteer Computing Systems — https://www.researchgate.net/publication/221648409_Collusion-Resistant_Sabotage-Tolerance_Mechanisms_for_Volunteer_Computing_Systems
- Borzunov et al., Petals: Collaborative Inference and Fine-tuning of Large Models (arXiv:2209.01188) - servers trusted — https://arxiv.org/abs/2209.01188
- Borzunov et al., Distributed Inference and Fine-tuning of LLMs Over the Internet (arXiv:2312.08361, App. H) - validator peers, disjoint-chain redundancy — https://ar5iv.labs.arxiv.org/abs/2312.08361
- Ryabinin et al., SWARM Parallelism (arXiv:2301.11913) - fault tolerance to churn, not malice — https://arxiv.org/html/2301.11913
- Gennaro, Gentry, Parno - Non-interactive Verifiable Computing: Outsourcing Computation to Untrusted Workers — https://www.semanticscholar.org/paper/Non-interactive-Verifiable-Computing:-Outsourcing-Gennaro-Gentry/9da2bf868e73cb340dff83d24503217562aef0a7
- Sun et al., zkLLM: Zero Knowledge Proofs for Large Language Models (CCS 2024) — https://hongyanz.github.io/publications/CCS_zkLLM.pdf
- A Survey of Zero-Knowledge Proof Based Verifiable Machine Learning (arXiv:2502.18535) - prover overhead, verifier cheapness — https://arxiv.org/html/2502.18535v1
- Tee.Fail: Breaking Trusted Execution Environments via DDR5 (2024/25) — https://tee.fail/files/paper.pdf
- Tee.Fail side-channel attack on TEEs - Linux security writeup and vendor mitigations — https://linuxsecurity.com/features/tee-fail-attack-linux-security
- TEE-based Key-Value Stores: a Survey (arXiv:2501.03118) - SGX/SEV attestation, MRENCLAVE, EPC/latency limits — https://arxiv.org/pdf/2501.03118
- Byzantine Fault Tolerance in Distributed Machine Learning: a Survey (arXiv:2205.02572) — https://arxiv.org/pdf/2205.02572