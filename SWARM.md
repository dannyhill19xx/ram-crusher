# Swarm of RAM Crushers — distributed design sketch

**The only honest way to add real FLOP/s and memory beyond one box: pool many cheap nodes.** This is distributed *hardware* (not one CPU doing more — see [TRAINING.md §1a](TRAINING.md)), and it is the sharpest expression of the mission: a swarm of commodity boxes cooperating to rival a giant's single big machine.

Status: design sketch + a built, tested placement layer (`ramcrusher/swarm.py`) and a measured network-overlap sim (`spike/swarm_sim.py`). Transport/replication are future work.

---

## 1. The binding constraint: the network wall

Every tier so far had a bandwidth ceiling; the swarm adds the slowest one yet. Consumer uplink ~50–100 Mbit/s ≈ **6–12 MB/s**; local RAM ≈ **50–100 GB/s**. The network is **~5,000–10,000× slower than local memory**, with high latency (10–100 ms RTT) and unreliable, churning nodes. So the swarm design obeys the same law as the rest of RAM Crusher — **move fewer bytes** — but now across the most expensive tier. Everything below is communication-*avoiding* by construction.

This is exactly why the real systems are built the way they are: **Petals** (arXiv:2209.01188 — run BLOOM-176B across volunteer nodes, only *activations* cross the wire), **Hivemind / SWARM parallelism** (arXiv:2301.11913 — fault-tolerant model-parallel training over unreliable, heterogeneous, poorly-connected devices), **DiLoCo** (arXiv:2311.08105 — data-parallel training that synchronizes only every ~500 steps), and low-communication optimizers (DisTrO). All of them minimize what crosses the network.

## 2. Three things you can distribute

| What | What crosses the network | Feasible over slow/consumer links? | Prior art |
|---|---|---|---|
| **Inference (pipeline)** — each node holds a few layers; activations flow node→node | small per token (one activation vector) | Yes for throughput/batch; interactive latency = sum of hops | Petals |
| **Memory / context** (our angle) — shard the [3b] semantic store + KV across nodes | only the **top-k relevant** chunks/KV per query | **Best fit**: our "move fewer bytes" makes this viable where naive sharding isn't | DHT + RAG |
| **Training** — data-parallel LoRA with rare sync | tiny adapter deltas, **infrequently** | Yes (DiLoCo-style rare sync tolerates slow WAN) | DiLoCo, Hivemind, SWARM |

## 3. Recommended architecture: each node is a full RAM Crusher; the swarm adds a network tier

```
Node = a complete RAM Crusher ([1] tiered store, [2] policy, [3b] store, budget guard)
Swarm memory hierarchy:   local RAM  ->  local NVMe  ->  PEER NODES (network tier)
```

**Primary mode — distributed memory/context** (most aligned, most feasible):
- The corpus/KV is sharded across nodes by a **consistent-hash ring** (`ramcrusher/swarm.py`, built + tested): adding/removing a node rehomes only ~1/N of shards — essential under churn.
- A query fans out; each node runs its local [2] policy and returns only its **top-k** relevant chunks/KV. Only those small, selected payloads cross the network.
- Because the network is the most expensive tier, **query-aware selection ([2]) matters MOST here** — you fetch only what is worth the round-trip. This is the same [2] policy, now scoring "is this worth a network fetch?" instead of "worth a KV-page load?".

**Secondary modes:** pipeline inference (Petals-style, for models too big for any one node) and DiLoCo-style distributed LoRA (to actually add training FLOP/s across nodes).

## 4. Our primitives extend cleanly to the network tier

- **`MemoryBudget` → network-tier budget/guard.** The never-swap directive (F3) generalizes: *never block on a network fetch you could have prefetched, and never fetch what selection rejects.* `weights + KV + (adapters) + (remote working set) ≤ budget`, with the network tier the last resort.
- **`prefetch_iter` → prefetch-over-network.** Measured (`spike/swarm_sim.py`): the same primitive hides network latency behind compute — **1.43× here vs 1.24× for NVMe**, because a network fetch is *pure wait* (releases the core, no memory-bandwidth contention) whereas an NVMe read fought the matmul for the memory bus. Overlap works *better* the more expensive/latency-bound the tier — a happy property for the swarm.
- **[2] policy → network-aware admission (✅ built + tested).** `Candidate.fetch_cost` + `KnapsackPolicy(net_budget, net_weight)` maximize relevance per *effective cost* (`tokens + net_weight·fetch_cost`) under both a token budget and a network budget: at equal relevance a **local** item outranks a **remote** one (no needless RTT), and `net_budget` caps how much is pulled over the wire — while a high-relevance remote item is still fetched when it's worth it. `DistributedStore` tags remote hits with a `fetch_cost` (bytes over the wire); the `Engine` passes it through, so the same policy is network-aware over the swarm and unchanged locally (fetch_cost 0). This is where selection matters most: the network is the priciest tier.

## 5. Fault tolerance & trust (consumer nodes are unreliable and untrusted)

- **Churn (✅ built + tested):** replication factor R per shard via `ring.replicas(key, R)` + `place_replicated(...)`; the coordinator fans out to all live peers and skips dead ones, so a killed node re-routes to a surviving replica. Merge **dedups** replicated hits. Tested: with R=2, killing one replica keeps the needle (found on the other); killing both loses it; with R=1 a single failure loses data. The multi-process demo (`spike/swarm_demo.py`) kills a live peer holding a needle replica mid-run and still answers CORRECTLY via the survivor. On node failure the ring rehomes only ~1/N keys (built-in to consistent hashing).
- **Trust — threat model (peers run code/data you don't control):**

  | Threat | Mitigation | Status |
  |---|---|---|
  | **Fabrication / tampering** — peer invents or alters a chunk to poison the answer | **HMAC-signed content**: the owner signs each chunk at trusted ingest; peers only relay signatures; the coordinator verifies every hit and drops bad ones. A peer without the owner key cannot forge. | ✅ built + tested (`sign` / `DistributedStore(secret=...)`; a forged high-relevance hit is rejected) |
  | **Omission / withholding** — peer silently drops a chunk it holds | replication R + fan-out to all live peers → a replica still serves it | ✅ built (replication + re-routing) |
  | **Score / ranking manipulation** — peer returns a *real, signed* chunk but inflates its relevance score to force it into the window | signatures don't cover the score → **coordinator must RE-SCORE retrieved chunks locally** (never trust peer scores) or take a quorum on scores | ⏭ residual — re-scoring is the buildable fix |
  | **Confidentiality / eavesdropping** — payloads readable in transit; peers see their shard | HMAC gives integrity+authenticity, **not** secrecy → **TLS** in transit + encryption-at-rest; a peer inherently sees its own shard (only homomorphic/encrypted search hides it — impractical today) | ✅ **TLS transport built** (`PeerServer(tls=…)` ssl-wraps the socket; ephemeral self-signed cert via `gen_self_signed_cert`; `DistributedStore(cafile=…)` verifies; tested: https served, plaintext client rejected, composes with HMAC — 3 tests). At-rest encryption + NAT still open |
  | **Sybil / colluding majority** — attacker spins up many nodes to defeat quorum | bound influence to **proven stored bytes** (storage binding) + **diversity-gated quorum** (count network-independence classes, not identities) + optional **PoW** identity cost + reputation | 🟡 **cost layers built + measured** (`ramcrusher/sybil.py`, `ramcrusher/placement.py`, `spike/sybil_cost.py`, `spike/sybil_placement_sim.py`): a 1000-node fake-capacity fleet earns **0** quorum weight (storage-binding); the **targeted** clone attack (store one small shard on many VMs → capture its quorum) is now **defeated for free** by the Diversity-Gated Quorum — same-subnet clones and RTT-co-located fake-distinct-ASN VMs collapse to **one** independence class (measured: raw-quorum CAPTURE → DGQ safe). **Still not solved** — a funded attacker renting **genuinely** distributed VMs (distinct subnet AND RTT) buys real classes and captures at ~8× cost/class (measured); network diversity is rentable → sublinear Sybil cost (*Scarcity Is Not Enough* arXiv:2605.29651; Seuken–Parkes impossibility, AAMAS'21). Petals/Hivemind/Bittensor don't fully solve it either. |
  | **Wrong compute** (distributed *inference* mode: peer runs a layer incorrectly) | BOINC-style redundant execution + agreement, TEE attestation, or verifiable computation | ⏭ for the inference mode; signing covers the retrieval mode |

  **Honest residual:** signing defeats fabrication/tampering (the poisoning attack that matters most for RAG) and replication defeats omission; score-manipulation and confidentiality now have built defenses (re-scoring/probes + TLS). Sybil now has **measured cost layers** (storage-binding makes a cheap fleet buy nothing; PoW prices identities) but is **not solved** — a funded attacker with real storage remains indistinguishable from a large honest contributor, which no permissionless system fully stops.

  **Recommended defense-in-depth (from verified deep research — [research/swarm_trust.md](research/swarm_trust.md), [swarm_integrity.md](research/swarm_integrity.md), [swarm_wan.md](research/swarm_wan.md)):**
  1. **Content authenticity — signed shards (✅ built).** Refinement: sign over a *canonical payload* `{corpus_id, doc_id, text}`, not bare text, so a valid chunk can't be replayed in the wrong context.
  2. **Result honesty — spot-check probes + reputation (✅ built + tested).** `ramcrusher/reputation.py`: `PeerReputation` (EMA credibility per peer) + `ProbeBook` (known-answer probes); `DistributedStore.probe()` spot-checks a peer against ground truth the coordinator planted, and `retrieve_scored` **down-weights hits by peer credibility**. Tested over real TCP: a lying peer (wrong probe answer) is derated within 3 probes and its content is ranked below the honest peer's — covering withholding *and* score-manipulation, on single-replica shards too (a probe needs no replica). Retrieval gives *free ground truth* (Sarmenta/BOINC/Petals). Honest limit: reactive, not preventive — a fresh identity gets one free shot; probes must be indistinguishable.
  3. **Quorum voting** across replicas handles *non-colluding* errors but tolerates only `f < n/3` Byzantine peers and can't cover single-replica shards — so it complements, not replaces, (2).
  4. **Confidentiality — wrap the HTTP transport in stdlib `ssl` TLS 1.3** (tiny private CA + shared token for peer auth); query privacy from the peer itself needs a TEE, which we **defer** (hardware dependency + a steady stream of side-channels — MicroScope, ÆPIC, Tee.Fail — means "treat a TEE as isolation, not a vault").

- **WAN transport:** the HTTP transport works over any TCP; `PeerServer(host="0.0.0.0")` serves on the WAN. Real deployment additionally needs **TLS** (confidentiality + peer auth via mTLS or a shared token) and **NAT traversal** (hole-punching or a rendezvous/relay) — the genuinely hard part over consumer connections. Minimal viable WAN transport: HTTP-over-TLS + a shared token + a relay for NAT'd peers; deferred beyond loopback.

## 6. Honest limits

- **Latency kills tight interactive** over WAN (sum-of-hops + RTT). The swarm's sweet spot is **batch and async-agentic** work, not sub-second chat — consistent with the whole project's regime verdict.
- **Bandwidth is the wall at every tier** — the recurring theme. The swarm doesn't escape it; it adds a slower tier and survives only by moving few, well-selected bytes.
- **Trust/verification and incentive** (why would nodes contribute?) are unsolved product questions, not just engineering.
- A swarm adds *hardware* — it does not make from-scratch full-size pretraining tractable on any single cheap node (that remains out of scope by physics, [TRAINING.md §1a](TRAINING.md)); it makes *big-model inference* and *distributed adaptation* reachable for people who own only cheap boxes.

## 7. Built so far / next

- ✅ **Placement:** `ConsistentHashRing` (`ramcrusher/swarm.py`, 5 tests) — balanced, minimal-disruption routing under churn.
- ✅ **Network overlap:** `spike/swarm_sim.py` — placement across peers + prefetch hiding network latency (1.43×).
- ✅ **Real transport:** `ramcrusher/net.py` — HTTP `PeerServer` (each holds a corpus shard) + `DistributedStore` fan-out/merge with dead-peer tolerance (4 integration tests over real TCP). `DistributedStore` is a **drop-in for `ContextStore`**, so the same `Engine` + `KnapsackPolicy` run over the swarm unchanged.
- ✅ **Multi-process demo:** `spike/swarm_demo.py` — 3 peer *processes* over real TCP (needle on one), coordinator fans out, applies [2] under budget, and the real 0.5B model answers CORRECTLY (needle fetched over the network) in ~9 s.
- ✅ **Replication + failure re-routing:** `ring.replicas` + `place_replicated` + merge dedup + dead-peer skip; tested (R=2 survives one failure, R=1 does not) and demoed (kill a replica mid-run, still answers).
- ✅ **Network-aware selection:** `KnapsackPolicy` with `fetch_cost`/`net_budget` (relevance per RTT); wired through `DistributedStore` + `Engine`.
- ✅ **Result honesty:** spot-check probes + `PeerReputation` credibility-weighting (`reputation.py`, wired into `DistributedStore.probe`/`retrieve_scored`); lying peers derated + down-weighted (tested).
- ✅ **Distributed training (DiLoCo-style):** `spike/diloco.py` — 2 nodes train a LoRA adapter locally and sync by averaging every H steps (`average_adapters`, unit-tested). Measured on CPU: **rare sync (every 25) matched frequent-sync accuracy (0.98 vs 0.97) at 25× less communication (64 KB vs 1600 KB)**; one-shot averaging underperformed (0.92 — adapters drift), so periodic sync matters. Only a ~1 KB adapter crosses per sync → viable over slow links. This is the swarm honestly *adding training FLOP/s*.
- ✅ **Trust (content authenticity):** HMAC-signed chunks + coordinator verification reject fabricated/tampered content from untrusted peers (tested); `PeerServer(host="0.0.0.0")` for WAN.
- ✅ **TLS transport built** (confidentiality in transit; composes with the existing HMAC integrity) — see the threat table.
- 🟡 **Sybil-cost layers built + measured:** `ramcrusher/sybil.py` (+ `spike/sybil_cost.py`, `tests/test_sybil.py`) — **storage binding** (proof-of-possession: a fresh-nonce challenge on the shard's canonical bytes; `SybilGuard` weights a peer by shards it *proves* it stores, so 1000 free identities earn **0** influence — the mission-aligned defense that wastes no CPU), **PoW identity** (contrast baseline; mint↔verify asymmetry 550×–830,000×, but burns inference CPU so it's the last resort). Composes with the reputation layer. **Not a solution — a cost floor.**
- 🟡 **Diversity-Gated Quorum built + measured** (`ramcrusher/placement.py`, `swarm.py::replicas_diverse`, `sybil.py::quorum_controlled_by_diverse`, `spike/sybil_placement_sim.py`, `tests/test_placement.py`) — closes the targeted-clone hole *for free*: quorum counts **network-independence classes** (connected components under same-/24-subnet **or** RTT-co-location), one saturating vote per class, so same-class clones add non-increasing weight (Game-of-Coding property, arXiv:2410.05540). Measured: same-subnet and RTT-spoofed fake-distinct-ASN fleets → **safe** (collapse to 1 class); only genuinely-diverse *rented* VMs capture, at ~8×/class. RTT-merge exploits that a node can add delay but can't look *closer* to all landmarks at once (FC2026). `replicas_diverse` places R replicas on R distinct classes. Honest residual: rentable diversity → sublinear cost (arXiv:2605.29651).
- ⏭ **Next:** coordinator-side re-scoring (defeat score manipulation); **NAT traversal** for real WAN (needs 2 real hosts — the genuinely hard, still-open part); at-rest encryption; scaling DiLoCo/LoRA to a real 0.5–1.5B; per-class PoW/stake as the residual Sybil floor.
