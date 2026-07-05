## WAN Transport for the RAM Crusher Swarm — Research Note

**Scope.** Moving the swarm off loopback HTTP onto the open Internet, where nodes are cheap, **untrusted**, unreliable consumer machines behind home/cellular NATs. The coordinator fans out queries, merges top-k, feeds an LLM. This note covers raw TCP/HTTP over WAN, TLS, NAT traversal, peer discovery, transport-stack trade-offs, and a minimal buildable MVP — with an explicit threat model at each layer.

---

### 1. Threat model up front (what "untrusted node" actually means)

There are three distinct trust problems, and transport security only touches one of them:

| Problem | Layer that solves it | In transport scope? |
|---|---|---|
| Wire eavesdropping / tampering | TLS | Yes |
| Endpoint authentication (is this a swarm member?) | TLS mutual auth / signed tokens | Yes |
| **Byzantine content** (node returns poisoned/wrong shards or lies about its top-k) | App-level: signed shards, redundancy + voting, reputation | **No** |
| **Sybil** (one adversary spins up many "nodes") | Admission control at a trust anchor | Partly (transport authenticates; policy gates) |
| Metadata / traffic analysis (who queried what) | E2E + cover traffic / mixing | **No** (a relay sees timing+size) |
| DoS / resource exhaustion | Rate limiting, quotas | **No** |

The single most important framing point: **RAM Crusher already has a coordinator.** That gives you a natural trust anchor and a natural relay/rendezvous, which lets you sidestep the two genuinely hard, unsolved-in-general problems (NAT hole punching and Sybil) for the MVP. Fully peer-to-peer systems (IPFS, BitTorrent) do not have this luxury and pay for it with STUN/TURN/ICE, DHTs, and proof-of-work.

---

### 2. Raw TCP / HTTP over WAN

`socket` + `http.server`/`http.client` work unchanged over WAN. What changes versus loopback:

- **Confidentiality/integrity: gone.** Anyone on-path (ISP, coffee-shop AP, backbone) can read and modify plaintext HTTP. On loopback this didn't matter; on WAN it is disqualifying for any private corpus/KV content or bearer credentials.
- **Reachability: gone.** A consumer node behind NAT has no inbound-reachable address. `bind()` on a private RFC-1918 address is invisible to the coordinator. This is the NAT problem (§4).
- **Framing/robustness.** WAN adds partial reads, resets, half-open connections, and latency variance that loopback hides. Raw sockets mean you hand-roll length-prefixed framing and timeouts. HTTP gives you framing (Content-Length/chunked), status codes, and headers for free — a strong reason to keep HTTP rather than drop to raw sockets.

**Verdict:** keep HTTP for framing/tooling; never run it as cleartext over WAN.

---

### 3. TLS — confidentiality + authentication (stdlib)

Python's stdlib [`ssl`](https://docs.python.org/3/library/ssl.html) module wraps the OpenSSL that ships with CPython, so **TLS 1.3 needs no pip install**. Use direction-specific contexts (`PROTOCOL_TLS_SERVER` / `PROTOCOL_TLS_CLIENT`), `load_cert_chain()`, `load_verify_locations()`, and `wrap_socket()`.

Three authentication postures, increasing strength:

1. **Server-auth TLS + shared bearer token.** Node verifies the coordinator's cert; every request carries a secret token in a header. Cheapest. Weakness: a *single shared* token means compromising one cheap node leaks the whole swarm's credential.
2. **Server-auth TLS + per-node token (HMAC).** Coordinator issues each node a distinct secret; requests carry `HMAC(secret, method|path|nonce|timestamp)`. Stdlib `hmac`/`hashlib`/`secrets`, and **`hmac.compare_digest` for constant-time comparison**. Per-node revocation, replay defense via nonce/timestamp. Still cheap, much better blast radius.
3. **Mutual TLS (mTLS).** Coordinator runs a tiny private CA; each node gets a client cert. Set `context.verify_mode = ssl.CERT_REQUIRED` on the server side to force client-cert presentation; inspect `getpeercert()` for identity. This is per-request cryptographic peer identity with no app-layer token logic.

**What TLS does NOT protect against** (worth stating explicitly to stakeholders): byzantine content from an authenticated-but-malicious node; a compromised coordinator (it is the trust anchor — own it, own everything); traffic-analysis metadata visible to a relay; DoS; and Sybil (an admitted node is "real" as far as TLS is concerned).

**The one unavoidable non-stdlib step:** the `ssl` module cannot *generate* certificates. You need either the `openssl` CLI (usually present) or the `cryptography` PyPI package to mint the CA and node certs/tokens. The handshake itself is pure stdlib. Because there is no public CA for private nodes, either **pin the coordinator cert by SHA-256 fingerprint** (simplest) or distribute your private CA cert to nodes at enrollment.

---

### 4. NAT traversal — the genuinely hard part

**The problem.** A consumer node has no globally routable address; its NAT only forwards inbound packets that match state created by a prior *outbound* packet. So the coordinator cannot dial a node cold.

**The standard toolbox (WebRTC/VoIP lineage):**
- **STUN** ([RFC 8489](https://datatracker.ietf.org/doc/html/rfc8489)) lets a node discover its public IP:port as seen from outside. The RFC is explicit: STUN "is *not* a NAT traversal solution by itself."
- **Hole punching** ([Ford, Srisuresh, Kegel, USENIX ATC 2005](https://pdos.csail.mit.edu/papers/p2pnat.pdf); [RFC 5128](https://www.rfc-editor.org/rfc/rfc5128)): both peers, coordinated via a rendezvous, fire outbound packets simultaneously so each NAT opens a return path. Measured success ~**82% of NATs for UDP, ~64% for TCP**.
- **TURN** ([RFC 8656](https://www.rfc-editor.org/info/rfc8656/)): a relay of last resort — the server forwards all traffic. Reliable but costs bandwidth/latency/money.
- **ICE** ([RFC 8445](https://www.rfc-editor.org/rfc/rfc8445.html)): the orchestration framework — gather candidates (local, STUN-reflexive, TURN-relayed), race connectivity checks, prefer direct, fall back to relay.

**Why it stays hard: symmetric NAT / CGNAT.** Symmetric NATs randomize the external port per-destination, so the port learned via STUN is useless for a third party — hole punching fails and you *must* relay. Carrier-grade NAT typically behaves this way and is pervasive: [Richter et al.](https://arxiv.org/pdf/1605.05606) measured CGNAT in **>90% of cellular ASes and >17% of broadband eyeball ASes**, with ~40% of cellular CGNs using symmetric mappings. A 2025 large-scale [libp2p/IPFS DCUtR measurement](https://arxiv.org/html/2510.27500v1) (4.4M attempts) pegs modern decentralized hole-punch success at only **~70% (±7%)** — meaning ~30% of pairs *still* need a relay even with a mature stack. [Tailscale's engineering write-up](https://tailscale.com/blog/how-nat-traversal-works) reaches the same conclusion: they get direct connections ">90% of the time" only by combining STUN + hole punching + port-mapping tricks, and keep DERP relays because two hard-NAT peers "will almost always need a relay."

**Automatic port-mapping (opportunistic, not reliable):** UPnP-IGD, NAT-PMP ([RFC 6886](https://www.rfc-editor.org/rfc/rfc6886.html)), and PCP ([RFC 6887](https://datatracker.ietf.org/doc/html/rfc6887)) let a node *ask its own router* to open a port. NAT-PMP/PCP are a clean 2-packet UDP exchange; UPnP-IGD is heavy (13 documents, XML/SSDP). They help on cooperative home routers but are absent/disabled on CGNAT, so they are a best-effort accelerator, never a guarantee.

**The MVP shortcut (this is the key insight):** you do not need hole punching at all if you *invert who dials*. NAT reliably permits **outbound** connections. Have each node **dial out to the coordinator over TLS and hold the connection open**; the coordinator delivers queries down that already-open channel. In stdlib this is a **long-poll / reverse-HTTP** loop: node does `GET /work` (coordinator blocks until a query arrives, then responds), node computes, node `POST /result`, repeat. No STUN, no TURN, no ICE, no inbound reachability required. Cost: the coordinator becomes a **relay and a single point of failure**, and it sees all metadata (but content stays E2E-encrypted under TLS to it, and can additionally be app-signed).

---

### 5. Peer discovery

- **Rendezvous / bootstrap node (MVP fit).** A small always-on public endpoint that nodes register with and the coordinator queries. In RAM Crusher the **coordinator *is* this rendezvous** — nodes announce shard-id + liveness on connect. Minimal, centralized, perfectly adequate until you outgrow one coordinator.
- **mDNS** (multicast UDP :5353): zero-config discovery but **LAN-only** — useless across the WAN. Handy only if some nodes are co-located.
- **DHT (Kademlia)** ([libp2p Kademlia](https://libp2p.io/docs/kademlia-dht/)): Internet-wide, decentralized discovery via a distributed key/value routing table, but still needs bootstrap peers and adds real complexity — and DHTs are themselves Sybil/eclipse-attack surfaces. Defer until you genuinely need to remove the central rendezvous.

---

### 6. Transport-stack trade-offs

| Option | Pros | Cons for this project | Stdlib? |
|---|---|---|---|
| **Raw TCP + `ssl`** | Full control, lowest overhead, tiny protocol | You hand-roll framing/retries/routing; more foot-guns | Yes |
| **HTTP/1.1 + `ssl`** (recommend) | Free framing, status codes, headers, trivial tooling (curl), long-poll works | HTTP/1.1 no multiplexing; per-request overhead | Yes |
| **gRPC (grpcio)** | HTTP/2 multiplexing, Protobuf (~75% smaller than JSON), bidi streaming, ~2.5–3× faster in Python benchmarks | Non-stdlib heavy dep, .proto toolchain, L7-only load balancing, opaque on the wire; overkill for MVP | No |
| **libp2p (py-libp2p)** | Batteries-included: transports, mTLS-like peer IDs, DCUtR hole punching, DHT, gossip | **Not production-ready (late 2025)** — TLS explicitly "experimental"; [py-libp2p](https://github.com/libp2p/py-libp2p) is "under development." Large surface for an MVP | No |
| **WebRTC (aiortc) / QUIC (aioquic)** | [aiortc](https://github.com/aiortc/aiortc)+aioice give real ICE/STUN/TURN hole punching; [aioquic](https://github.com/aiortc/aioquic) gives QUIC (RFC 9000) w/ built-in TLS 1.3, multiplexing, connection migration | Non-stdlib; WebRTC signaling+ICE is a lot of machinery; only needed once you want direct node↔node | No |

**Reading:** gRPC's win is high-QPS internal service meshes where you control both ends and payloads are large/frequent — not a swarm of flaky consumer nodes doing occasional retrieval. libp2p is the "right" long-term answer for decentralization but its Python impl isn't ready and it front-loads enormous complexity. **HTTP/1.1 + stdlib `ssl` is the pragmatic sweet spot for the MVP.**

---

### 7. Churn (nodes constantly joining/leaving/dying)

Consumer nodes are unreliable by definition. MVP: **coordinator-side heartbeats** — the long-poll loop already proves liveness; mark a node dead after N missed cycles, drop its shard from fan-out, re-replicate if needed. Simple and centralized.

When you outgrow a single coordinator, adopt **SWIM** ([Das, Gupta, Motivala, 2002](https://www.cs.cornell.edu/projects/Quicksilver/public_pdfs/SWIM.pdf)): O(1) per-node failure-detection load (vs O(n²) naive heartbeats), gossip-style dissemination, and — critically for flaky nodes — a **suspicion mechanism + incarnation numbers** that avoids declaring a node dead on a transient blip. This is what Consul/Serf/Nomad use. Defer, but design the membership abstraction so SWIM can slot in.

---

### 8. Sybil (genuinely hard, but bounded here)

[Douceur, 2002](https://www.microsoft.com/en-us/research/publication/the-sybil-attack/) proved the pessimistic result: **without a logically central certifying authority, Sybil attacks are always possible.** Permissionless systems resort to proof-of-work/stake to make identities *costly*.

RAM Crusher's escape hatch: it **has** a central authority — the coordinator. Gate admission (invite/enrollment, per-node cert or token issuance) and Sybil is *bounded by your admission policy* rather than unpreventable. This does **not** stop an admitted node from misbehaving (byzantine content) — that needs app-level redundancy/voting/signed shards, which is out of transport scope. Full open-membership Sybil resistance (PoW, stake, social-graph) should be **deferred** unless/until you go permissionless.

---

### 9. What's genuinely hard vs. what the coordinator lets you dodge

- **Genuinely hard (unsolved in general):** symmetric-NAT/CGNAT traversal (always needs a relay for ~30%+ of pairs); open-membership Sybil resistance; byzantine content integrity.
- **Dodged for MVP by having a coordinator:** it doubles as rendezvous + relay (nodes dial out → NAT is a non-issue), as the CA/token issuer (admission-gated Sybil), and as the heartbeat monitor (churn).

---

## Recommendation

Build now (all stdlib except cert generation): (1) Keep HTTP/1.1 but wrap every socket in stdlib `ssl` TLS 1.3. Mint a tiny private CA once with the `openssl` CLI (or the `cryptography` lib) — this is the only non-stdlib step. (2) Auth = server-auth TLS with the coordinator cert pinned by SHA-256 fingerprint on nodes, plus a PER-NODE HMAC token in a request header (stdlib `hmac`/`hashlib`/`secrets`, verified with `hmac.compare_digest`, with a nonce+timestamp to stop replay). Upgrade to mTLS (`verify_mode = CERT_REQUIRED`, identify via `getpeercert()`) when you want cryptographic per-request identity — same stdlib, small delta. (3) Solve NAT by inversion, not hole punching: nodes DIAL OUT to the coordinator over TLS and run a long-poll loop (`GET /work` blocks until a query is ready → node computes → `POST /result` → repeat). The coordinator is thus rendezvous + relay + heartbeat monitor in one, and no node needs an inbound-reachable address. (4) Churn = mark a node dead after N missed long-poll cycles and drop its shard from fan-out. (5) Sybil = gate admission at enrollment (coordinator issues the per-node token/cert); that is your Sybil boundary. State clearly to stakeholders that TLS does NOT protect against a malicious node returning bad shards — plan app-level content integrity (hash/sign each shard, replicate + cross-check top-k) as the next slice. Defer until the MVP is proven: direct node-to-node hole punching via aiortc/aioice (STUN/TURN/ICE), gRPC/Protobuf, QUIC (aioquic), py-libp2p + Kademlia DHT discovery, full SWIM gossip membership, and any TEE/attestation for content trust. Only invest in STUN+TURN+ICE when the coordinator's relay bandwidth becomes the bottleneck; when you do, budget for a TURN-style relay because ~30% of node pairs will never hole-punch (symmetric NAT/CGNAT).

## ⚠️ Verification corrections

- **[REVISED]** 1. Python stdlib ssl gives TLS 1.3 + server auth + optional mTLS (CERT_REQUIRED) with no third-party package, BECAUSE CPython links the platform OpenSSL.
  - The capability is correct: stdlib ssl.SSLContext supports TLS 1.3 and mutual auth (server-side verify_mode=CERT_REQUIRED + load_verify_locations for the client CA) with no third-party package. But the stated MECHANISM is wrong, especially on this Windows repo: CPython on Windows bundles its OWN OpenSSL (ships libssl/libcrypto DLLs from the cpython binary-dependencies repo, dynamically linked since 3.7); official macOS builds also bundle OpenSSL. Only Linux distro builds link the system/platform OpenSSL. So 'because CPython links the platform OpenSSL' is false here. Also: TLS 1.3 requires the underlying OpenSSL >=1.1.1 (per Python docs), and CERT_REQUIRED enforces mTLS only when set on the SERVER context AND a client-CA is loaded.

## Sources
- RFC 8445 — Interactive Connectivity Establishment (ICE) — https://www.rfc-editor.org/rfc/rfc8445.html
- RFC 8489 — Session Traversal Utilities for NAT (STUN) — https://datatracker.ietf.org/doc/html/rfc8489
- RFC 8656 — Traversal Using Relays around NAT (TURN) — https://www.rfc-editor.org/info/rfc8656/
- RFC 5128 — State of P2P Communication across NATs — https://www.rfc-editor.org/rfc/rfc5128
- Ford, Srisuresh, Kegel — Peer-to-Peer Communication Across Network Address Translators (USENIX ATC 2005) — https://pdos.csail.mit.edu/papers/p2pnat.pdf
- Douceur — The Sybil Attack (IPTPS 2002, Microsoft Research) — https://www.microsoft.com/en-us/research/publication/the-sybil-attack/
- Das, Gupta, Motivala — SWIM: Scalable Weakly-consistent Infection-style Process Group Membership (Cornell, 2002) — https://www.cs.cornell.edu/projects/Quicksilver/public_pdfs/SWIM.pdf
- Python stdlib ssl — TLS/SSL wrapper for socket objects — https://docs.python.org/3/library/ssl.html
- libp2p specs — Hole Punching (DCUtR + Circuit Relay v2) — https://github.com/libp2p/specs/blob/master/connections/hole-punching.md
- libp2p docs — NAT Traversal concepts — https://docs.libp2p.io/concepts/nat/
- Challenging Tribal Knowledge — Large-Scale Measurement of Decentralized NAT Traversal (DCUtR in IPFS, 2025) — https://arxiv.org/html/2510.27500v1
- Richter et al. — A Multi-perspective Analysis of Carrier-Grade NAT Deployment — https://arxiv.org/pdf/1605.05606
- RFC 6886 — NAT Port Mapping Protocol (NAT-PMP) — https://www.rfc-editor.org/rfc/rfc6886.html
- RFC 6887 — Port Control Protocol (PCP) — https://datatracker.ietf.org/doc/html/rfc6887
- aiortc — WebRTC/ORTC (ICE/STUN/TURN) for Python — https://github.com/aiortc/aiortc
- aioquic — QUIC and HTTP/3 for Python (TLS 1.3, RFC 9000) — https://github.com/aiortc/aioquic
- py-libp2p — Python libp2p (under development) — https://github.com/libp2p/py-libp2p
- Tailscale — How NAT traversal works — https://tailscale.com/blog/how-nat-traversal-works
- libp2p — Kademlia DHT peer discovery — https://libp2p.io/docs/kademlia-dht/