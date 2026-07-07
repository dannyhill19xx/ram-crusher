"""Swarm Sybil-cost mechanisms (SWARM.md §5 — the last open trust item).

Sybil resistance in a permissionless swarm is genuinely UNSOLVED (Petals/Hivemind
don't solve it either). This module does NOT claim to solve it; it builds three
*cost* layers, each of which raises the price of a specific Sybil attack and each
of which has a specific, documented hole. `spike/sybil_cost.py` measures exactly
what each does and does not stop.

The design constraint that makes this project's answer different: RAM Crusher's
whole thesis is "CPU is precious — never waste cycles." Classic proof-of-work
(deliberately burning CPU) is therefore *anti-thetical* to the mission — it burns
the very cores we want for inference. So the PRIMARY layer here binds influence to
a *useful* resource the swarm already needs — the shards a node actually stores —
and PoW is included only as the contrast baseline.

Three layers (compose; none alone is sufficient):
  1. proof-of-possession  — a node's influence is bounded by the shards it can
     PROVE (fresh-nonce challenge) it stores NOW. Stops FAKE-CAPACITY Sybils
     (claim 1000 shards, store none). Hole: a small shard can be really stored on
     many cheap VMs, so it does NOT stop a *targeted* attack on one shard's quorum.
  2. proof-of-work        — costly-to-mint identity (leading-zero-bits puzzle).
     Raises the per-identity price (helps the targeted case). Holes: a botnet/ASIC
     defeats CPU PoW, AND it burns our inference CPU — so it is the LAST resort.
  3. placement diversity  — a shard's replicas must sit on distinct identities/ASNs;
     the consistent-hash ring already spreads them, and requiring network-identity
     diversity raises the targeted-attack bar without burning CPU.

Reputation (`reputation.py`) is the orthogonal REACTIVE layer (catches lying about
content); this module is the PREVENTIVE layer (raises the cost of minting influence).
Pure stdlib (`hashlib`), honest and testable.
"""

import hashlib
import hmac


# ------------------------------------------------------------------ layer 1
def possession_response(shard_bytes: bytes, nonce: bytes) -> bytes:
    """Peer side: prove you hold `shard_bytes` NOW by hashing them with a fresh
    coordinator nonce. A peer that discarded the bytes (fake capacity) cannot
    compute this; the fresh nonce blocks pre-computation/replay."""
    h = hashlib.sha256()
    h.update(nonce)
    h.update(shard_bytes)
    return h.digest()


def verify_possession(shard_bytes_truth: bytes, nonce: bytes, response: bytes) -> bool:
    """Coordinator side: recompute from the commitment (the canonical bytes known
    at trusted ingest) and compare. Constant-time compare (defensive)."""
    expected = possession_response(shard_bytes_truth, nonce)
    return hmac.compare_digest(expected, response)


# ------------------------------------------------------------------ layer 2
def _leading_zero_bits(digest: bytes) -> int:
    n = 0
    for byte in digest:
        if byte == 0:
            n += 8
            continue
        # count leading zeros within this byte, then stop
        n += 8 - byte.bit_length()
        break
    return n


def mint_identity(node_id: str, difficulty: int, max_iters: int = 1 << 26):
    """Attacker side: find a nonce so sha256(node_id||nonce) has >= `difficulty`
    leading zero bits. Cost is ~2^difficulty hashes (exponential in difficulty).
    Returns (nonce:int, iters_done) or (None, max_iters) if it gave up."""
    prefix = node_id.encode()
    for nonce in range(max_iters):
        d = hashlib.sha256(prefix + nonce.to_bytes(8, "big")).digest()
        if _leading_zero_bits(d) >= difficulty:
            return nonce, nonce + 1
    return None, max_iters


def verify_identity(node_id: str, nonce: int, difficulty: int) -> bool:
    """Defender side: ONE hash, O(1) regardless of difficulty — the whole point of
    PoW is this attacker/defender cost asymmetry."""
    if nonce is None:
        return False
    d = hashlib.sha256(node_id.encode() + nonce.to_bytes(8, "big")).digest()
    return _leading_zero_bits(d) >= difficulty


# ------------------------------------------------------------- admission/weight
class SybilGuard:
    """Bounds a peer's swarm influence by PROVEN useful resource commitment
    instead of by mere existence — so a fleet of free identities cannot swamp
    quorum. `commitments` maps shard_id -> canonical bytes (known at trusted
    ingest; the same bytes the owner HMAC-signs in net.py).

    A peer earns weight only for shards it answers a fresh possession challenge
    on. Optionally requires a valid PoW identity to be counted at all (layer 2).
    This is the PREVENTIVE complement to PeerReputation's REACTIVE credibility.
    """

    def __init__(self, commitments: dict, difficulty: int = 0):
        self.commitments = dict(commitments)     # shard_id -> truth bytes
        self.difficulty = difficulty             # 0 = PoW gate off (storage-only)
        self._identity_ok = {}                   # peer -> bool (passed PoW gate)
        self._proven = {}                        # peer -> set(shard_id) proven this epoch

    def admit(self, peer: str, pow_nonce=None) -> bool:
        """Layer-2 gate: with difficulty>0 a peer must present a valid PoW identity
        to be counted at all. With difficulty==0 every peer is admitted (storage
        binding alone decides weight)."""
        ok = self.difficulty == 0 or verify_identity(peer, pow_nonce, self.difficulty)
        self._identity_ok[peer] = ok
        return ok

    def challenge(self, peer: str, shard_id: str, nonce: bytes, response: bytes) -> bool:
        """Layer-1: record that `peer` proved possession of `shard_id`. Returns
        whether the proof was valid; only valid proofs grant weight."""
        truth = self.commitments.get(shard_id)
        if truth is None:
            return False
        ok = verify_possession(truth, nonce, response)
        if ok:
            self._proven.setdefault(peer, set()).add(shard_id)
        return ok

    def proven_shards(self, peer: str) -> int:
        return len(self._proven.get(peer, ()))

    def weight(self, peer: str) -> int:
        """Effective influence = number of distinct shards the peer PROVED it
        stores (0 if it failed the PoW gate). A fake-capacity Sybil proves nothing
        -> weight 0. A real contributor storing k shards -> weight k. To wield N
        units of influence an attacker must actually store N shards' worth of data
        (or, for a targeted single-shard attack, spin up cheap VMs — see the honest
        hole in the module docstring)."""
        if self.difficulty > 0 and not self._identity_ok.get(peer, False):
            return 0
        return self.proven_shards(peer)

    def quorum_controlled_by(self, peers, shard_id: str) -> bool:
        """True iff the given set of `peers` (e.g. an attacker's identities) between
        them hold a MAJORITY of the PROVEN replicas of `shard_id` — i.e. they could
        outvote honest replicas in quorum. This is the OLD raw-identity rule; it is
        left intact because it DOCUMENTS the targeted-Sybil hole (a same-subnet clone
        fleet captures it). `quorum_controlled_by_diverse` is the fix."""
        holders = [p for p in self._proven if shard_id in self._proven[p] and self.weight(p) > 0]
        if not holders:
            return False
        attacker = [p for p in holders if p in set(peers)]
        return len(attacker) * 2 > len(holders)

    def quorum_controlled_by_diverse(self, peers, shard_id: str, classof) -> bool:
        """Diversity-gated quorum (the targeted-Sybil FIX, SWARM.md §5): among peers that
        PROVED possession of `shard_id` (the per-shard zero-evidence gate — no cross-shard
        reputation laundering), group holders by network-independence class (`classof`,
        see ramcrusher.placement) and give each class ONE saturating vote. A class counts
        for the attacker iff the attacker holds a strict majority WITHIN that class, so
        cloning a shard onto N same-class VMs adds non-increasing weight (Game-of-Coding,
        arXiv:2410.05540). The attacker captures iff it controls a strict majority of the
        DISTINCT classes serving the shard — i.e. it must acquire genuinely independent
        network positions, not just more VMs.

        Honest residual: a funded attacker renting genuinely-diverse infrastructure buys
        real distinct classes and still captures — a cost floor, not a solution
        (Scarcity Is Not Enough, arXiv:2605.29651)."""
        holders = [p for p in self._proven if shard_id in self._proven[p] and self.weight(p) > 0]
        if not holders:
            return False
        atk = set(peers)
        by_class = {}
        for p in holders:
            by_class.setdefault(classof(p), []).append(p)
        attacker_classes = sum(1 for ps in by_class.values()
                               if sum(p in atk for p in ps) * 2 > len(ps))
        return attacker_classes * 2 > len(by_class)
