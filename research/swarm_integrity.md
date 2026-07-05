## Integrity & Authenticity for Distributed Retrieval (RAM Crusher swarm)

### 1. Threat model and trust boundaries

The swarm is: a **trusted ingest** pipeline that builds the corpus/embeddings; **untrusted, unreliable peers** that each hold a shard and answer `/retrieve`; a **coordinator** that fans out, merges top-k, and feeds the LLM. The coordinator is the *verifier* and is trusted; peers are Byzantine (may fabricate, tamper, drop, lie about scores, collude) and the network is currently plaintext loopback HTTP (`ramcrusher/net.py`), later a real WAN.

The canonical taxonomy for "can I trust an answer from an untrusted server holding my data" is **correctness (a.k.a. soundness/authenticity), completeness, and freshness** — established in the outsourced-database literature (Li et al., *Dynamic Authenticated Index Structures for Outsourced Databases*; Kollios et al.). Content signing addresses only *correctness*. That framing drives the whole analysis below.

A key symmetric-crypto fact governs the design: **HMAC needs a shared secret, and anyone who can verify can also forge.** Therefore the ingest key must live only at **trusted ingest (signs)** and **coordinator (verifies)**; peers store opaque `(payload, tag)` blobs and return them verbatim. Peers must **never** hold the key — otherwise they can fabricate freely.

### 2. What each mechanism does (precisely)

**HMAC-signed chunks (symmetric MAC, RFC 2104).** `tag = HMAC-SHA256(K_ingest, canonical(chunk))`. Provably unforgeable if the hash behaves as a PRF (Bellare–Canetti–Krawczyk, Crypto'96), and immune to the length-extension pitfall of a naive `H(key‖msg)`. Gives **authenticity + integrity** relative to the ingest/coordinator trust boundary. Gives **no confidentiality** and **no non-repudiation** (symmetric). Verify with `hmac.compare_digest` (constant-time; Python docs explicitly recommend it over `==` "to reduce the vulnerability to timing attacks").

**Content-addressed storage / Merkle trees.** Content addressing (`CID = H(content)`, as in Git/IPFS) makes storage self-verifying and tamper-evident *once you know the true hash from a trusted source*. A **Merkle tree** commits an entire corpus to one root; an **inclusion proof** (audit path, O(log n) sibling hashes) proves "this chunk is in the committed set," and a **consistency proof** proves one tree is an append-only superset of an earlier one (RFC 6962, Certificate Transparency). Signing the root once amortizes authenticity over the whole corpus and enables append-only/revocation epochs (a signed-tree-head per epoch). **Limit:** inclusion proofs prove membership, not that the peer returned *all* matching chunks for a query, unless the tree is an authenticated data structure keyed by the query predicate (range/order). Semantic top-k has no natural total order, so plain Merkle membership does not yield query completeness.

**Digital signatures (asymmetric).** Public-key signatures add **public verifiability** and **non-repudiation** (verifiers cannot forge). Needed only if multiple mutually-distrusting parties (clients, several coordinators) must verify, or you want a signed Merkle root anyone can check. **Not in the Python stdlib** — Ed25519/RSA require `cryptography` or `PyNaCl`. For a single trusted coordinator, they buy nothing over HMAC.

### 3. The attack matrix — what content signing defeats vs. what remains

| Attack | Defeated by HMAC-signed chunks? | Why / residual requirement |
|---|---|---|
| **(a) Fabrication of new content** | **YES** | Peer lacks `K_ingest`, so it cannot produce a valid tag for content ingest never signed (RFC 2104 unforgeability). *Caveats:* key must stay off peers; MAC must bind full identity (see §4) or splicing reintroduces forgery; signing does **not** stop *ingest-time* poisoning — a poisoned doc fed to trusted ingest is happily signed (PoisonedRAG, Zou et al. 2024). |
| **(b) Tampering with signed content** | **YES** | Any bit-flip invalidates the tag; coordinator rejects on `compare_digest` mismatch. Same key/binding caveats. |
| **(c) Omission of results** | **NO** | A MAC authenticates only what *is* returned; it is silent about *absence/completeness*. A peer can drop matching chunks or claim "no hits." Residual needs **replication + cross-replica reconciliation** (honest-majority-per-shard) and **storage auditing** (PDP/PoR, §5). Formal completeness proofs exist for ordered predicates (adjacency/boundary proofs, Li et al.) and even for similarity/top-k (VSQ, SVkNN, Sorted-Merkle-tree top-k) but are heavyweight ADS constructions, not stdlib-buildable over a sharded untrusted swarm. |
| **(d) Score / ranking manipulation** | **NO** | The relevance score is a **query-time** function (BM25 / cosine vs. query embedding); it is unknown at ingest and therefore **cannot be signed**. A peer can return a real, validly-signed chunk with an inflated score (promotion) or deflate a rival. This is a live RAG attack class (PoisonedRAG "cheating tokens" that raise retrieval rank). Residual: **coordinator recomputes the score itself from a signed embedding** (best, stdlib), or redundant compute across replicas + agreement. |
| **(e) Confidentiality** | **NO** | HMAC/signatures provide integrity/authenticity, never secrecy; payloads are plaintext to the peer and (today) to the network. Residual: **TLS in transit** (`ssl` is stdlib API but needs OpenSSL + certs/PKI). Against the peer *itself*: essentially incompatible with letting the peer do retrieval on plaintext — needs a **TEE / PIR / searchable-encryption** dependency (non-stdlib), and even shipping embeddings for coordinator-recompute leaks (embedding-inversion). |

**Also not defeated by a bare content MAC:**
- **Freshness / replay.** A once-valid tag stays valid forever, so a peer can replay deleted/superseded content. Because peers can't hold the key, you cannot have them MAC a per-query nonce; freshness must be baked into **signed metadata** (an `epoch`/version) plus coordinator-side monotonic min-epoch and a revocation set / fresh signed root per epoch (CT-style STH).
- **Splicing / substitution / cross-corpus replay** if the MAC covers only the text (see §4).

### 4. The binding requirement (do this or (a)/(b) leak)

Sign a **canonical serialization of every field that matters**, not just text:
`tag = HMAC(K, canonical{corpus_id, doc_id, chunk_index, epoch, content, embedding})`.
Omitting `doc_id`/`chunk_index` allows returning chunk A's text under chunk B's identity; omitting `corpus_id` allows cross-corpus replay; omitting `epoch` allows downgrade to stale content. This is domain separation; `hashlib.blake2b(key=..., person=...)` supports it natively in stdlib (keyed BLAKE2 is itself a MAC and is faster than HMAC-SHA256).

### 5. Residuals and what each needs

- **Omission → replication + quorum + audit.** Place each shard on R independent nodes (`ramcrusher/swarm.py` already has `ring.replicas` / `place_replicated`, tested at R=2); over-fetch k'>k per peer and reconcile across replicas so an honest replica supplies what a malicious one drops. Assumption: **at least one honest, live replica per shard** — a shard whose replicas all collude or are offline loses data silently. Add a **poor-man's PDP** (Ateniese et al., CCS'07) / **PoR** (Juels–Kaliski, CCS'07): periodically challenge a peer for a random `(doc_id, chunk_index)` it should hold and verify the tag, deterring wholesale storage-dropping. Full per-query completeness proofs for semantic top-k are research-grade (VSQ) — **defer**.
- **Score manipulation → coordinator recompute.** Sign the embedding at ingest; peer returns `(content, embedding, tag)`; coordinator verifies the tag, then computes `score = sim(q, signed_embedding)` and **discards the peer-reported score entirely**. This defeats promotion/deflation for any returned candidate and reduces the problem to omission (the easier residual). Cost: embeddings cross the wire (bigger payload, confidentiality leak) and O(candidates) vector ops on the coordinator.
- **Freshness/revocation → signed epochs.** Monotonic epoch in the signed payload + coordinator min-epoch and tombstone set.
- **Confidentiality → TLS now, TEE later.** `ssl` (stdlib) for transit once off loopback; peer-side secrecy is out of stdlib scope.

### 6. Concrete gap in the current code

`ramcrusher/net.py` defines `sign()` (HMAC-SHA256 over chunk text) with an accurate docstring about its limits, **but the tag is never attached or verified**: `PeerServer` `/retrieve` returns `{"text","score","source"}` with no tag, and `DistributedStore._ask` trusts `h["score"]` verbatim, then the merge dedups by text keeping **max** score. So today the swarm has *none* of the integrity guarantees the docstring implies, and score-inflation is trivially decisive — a peer returning any real chunk with `score=inf` wins top-k. Wiring in §7 closes this.

### 7. Minimal stdlib recommendation

Buildable now, `hmac`/`hashlib`/`secrets`/`json`/`ssl` only:
1. **Sign at ingest, verify at coordinator** over the full canonical payload (§4). Peer stores/returns `(payload, tag)` opaquely; coordinator rejects on `hmac.compare_digest` mismatch. Defeats (a),(b),splicing,cross-corpus,downgrade. (~40 lines.)
2. **Coordinator recomputes scores** from the signed embedding; ignore peer scores. Defeats (d) and fixes the `h["score"]` trust bug.
3. **Raise replication (R≥3) + cross-replica reconciliation + over-fetch**, reusing the existing ring. Mitigates (c) under honest-majority-per-shard.
4. **Periodic tag-challenge audit** of random held chunks (poor-man's PDP). Deters storage-omission.
5. **Signed epoch + coordinator min-epoch/revocation set** for freshness.
6. **Enable stdlib `ssl`/TLS** when leaving loopback for transit confidentiality (needs certs/OpenSSL — the only unavoidable operational dependency here).

**Defer / genuinely needs a real dependency:** asymmetric signatures (`cryptography`/`PyNaCl`) only if you need public verifiability/non-repudiation or a client-verifiable signed Merkle root; full completeness proofs for semantic top-k (VSQ/SVkNN-class ADS); confidentiality *against the peer* (TEE / PIR / searchable encryption). Keep the trust root explicit: **content signing pushes all trust onto the ingest pipeline and the key — it authenticates provenance, never truth.**

---

## Recommendation

Build now, stdlib-only (hmac, hashlib, secrets, json, ssl): (1) Sign at ingest and verify at the coordinator over a canonical payload binding {corpus_id, doc_id, chunk_index, epoch, content, embedding}; peers store/return (payload, tag) opaquely and the coordinator rejects on hmac.compare_digest mismatch — defeats fabrication, tampering, splicing, cross-corpus replay, and epoch-downgrade. (2) Have the coordinator recompute relevance scores from the signed embedding and ignore peer-reported scores — defeats score/ranking manipulation and fixes the current net.py bug that trusts h['score']. (3) Raise replication to R>=3 with over-fetch and cross-replica reconciliation over the existing consistent-hash ring — mitigates omission under an honest-majority-per-shard assumption. (4) Add a periodic tag-challenge audit (poor-man's PDP) to deter wholesale storage-dropping. (5) Carry a signed epoch plus coordinator-side min-epoch/revocation set for freshness. (6) Turn on stdlib ssl/TLS when leaving loopback for transit confidentiality (needs certs/OpenSSL — the one unavoidable operational dependency). Defer until actually needed: asymmetric signatures (cryptography/PyNaCl) only for public verifiability/non-repudiation or a client-verifiable Merkle root; full semantic-top-k completeness proofs (VSQ/SVkNN-class ADS); and confidentiality against the peer itself (TEE/PIR/searchable encryption). Treat the ingest pipeline plus the HMAC key as the sole trust root: signing authenticates provenance, never truth.

## Sources
- RFC 2104 — HMAC: Keyed-Hashing for Message Authentication (Krawczyk, Bellare, Canetti) — https://www.rfc-editor.org/rfc/rfc2104.html
- RFC 6962 — Certificate Transparency (Merkle inclusion & consistency proofs, append-only log) — https://datatracker.ietf.org/doc/html/rfc6962
- Ateniese et al., Provable Data Possession at Untrusted Stores (CCS'07) — https://web.njit.edu/~crix/publications/pdp.pdf
- Juels & Kaliski, PORs: Proofs of Retrievability for Large Files (CCS'07) — via Proofs of Retrievability formalization — https://link.springer.com/chapter/10.1007/978-3-642-00457-5_8
- Li, Hadjieleftheriou, Kollios, Reyzin — Dynamic Authenticated Index Structures for Outsourced Databases (correctness + completeness) — https://www.cs.bu.edu/~reyzin/papers/auth-db.pdf
- Authenticated Index Structures for Outsourced Databases (Kollios et al., chapter) — https://www.cs.bu.edu/~gkollios/Papers/adschapter.pdf
- Zou, Geng, Wang, Jia — PoisonedRAG: Knowledge Corruption Attacks to RAG (retrieval-rank manipulation via cheating tokens) — https://www.semanticscholar.org/paper/PoisonedRAG:-Knowledge-Corruption-Attacks-to-of-Zou-Geng/f4e06256ab07727ff4e0465deea83fcf45012354
- Lightweight Verifiable Blockchain Top-k Queries (Sorted Merkle Tree ADS for verifiable top-k over untrusted nodes) — https://www.sciencedirect.com/science/article/abs/pii/S0167739X24000827
- VSQ: Enabling efficient and verifiable similarity queries in blockchain databases (soundness + completeness ADS for similarity search) — https://www.sciencedirect.com/science/article/abs/pii/S095741742501437X
- Python stdlib — hmac module (compare_digest constant-time comparison; timing-attack guidance) — https://docs.python.org/3/library/hmac.html
- Python stdlib — hashlib (SHA-256, keyed BLAKE2 as MAC with person/salt domain separation) — https://docs.python.org/3/library/hashlib.html
- Python stdlib — ssl module (TLS API over OpenSSL) — https://docs.python.org/3/library/ssl.html