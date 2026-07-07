"""Sybil-cost layers (ramcrusher.sybil, SWARM.md §5). Locks what each layer
provably does — and the docstrings/spike stay honest about what it does NOT."""
from ramcrusher.sybil import (
    possession_response, verify_possession,
    mint_identity, verify_identity, _leading_zero_bits,
    SybilGuard,
)


# ---- layer 1: proof-of-possession ----
def test_possession_holder_passes_impostor_fails():
    shard = b"the vault access code is 91473 " * 40
    nonce = b"coordinator-fresh-nonce-1"
    resp = possession_response(shard, nonce)            # a real holder can answer
    assert verify_possession(shard, nonce, resp)
    # a Sybil that claims the shard but stored nothing (or the wrong bytes) fails
    assert not verify_possession(shard, nonce, possession_response(b"garbage", nonce))


def test_possession_fresh_nonce_blocks_replay():
    shard = b"payload" * 100
    r1 = possession_response(shard, b"nonce-A")
    # an old proof does not satisfy a new challenge -> can't precompute/replay
    assert not verify_possession(shard, b"nonce-B", r1)


# ---- layer 2: proof-of-work identity ----
def test_pow_mint_verifies_and_is_asymmetric():
    node = "peer-xyz"
    nonce, iters = mint_identity(node, difficulty=8)
    assert nonce is not None
    assert verify_identity(node, nonce, difficulty=8)   # one hash, O(1) to check
    # minting actually did work (found a rare digest), verify is trivially cheap
    assert iters >= 1


def test_pow_rejects_tampered_or_underdifficult():
    node = "peer-xyz"
    nonce, _ = mint_identity(node, difficulty=8)
    assert not verify_identity(node, nonce + 1, difficulty=8)   # tampered nonce
    assert not verify_identity("other-peer", nonce, difficulty=8)  # identity bound to node_id
    assert not verify_identity(node, None, difficulty=8)


def test_leading_zero_bits():
    assert _leading_zero_bits(b"\x00\x00\xff") == 16
    assert _leading_zero_bits(b"\x0f\xff") == 4
    assert _leading_zero_bits(b"\xff") == 0


# ---- admission/weight: influence bounded by proven storage ----
def _prove(guard, peer, shard_id):
    nonce = f"n-{peer}-{shard_id}".encode()
    resp = possession_response(guard.commitments[shard_id], nonce)
    return guard.challenge(peer, shard_id, nonce, resp)


def test_fake_capacity_sybil_gets_zero_weight():
    commits = {f"s{i}": (f"real-shard-{i}" * 50).encode() for i in range(5)}
    guard = SybilGuard(commits)
    # honest node actually stores s0,s1,s2 -> proves them
    for s in ("s0", "s1", "s2"):
        assert _prove(guard, "honest", s)
    assert guard.weight("honest") == 3
    # a fleet of fresh Sybils that store NOTHING can prove nothing -> weight 0 each
    for sy in ("sybil0", "sybil1", "sybil2", "sybil3"):
        assert guard.weight(sy) == 0
    # a Sybil that LIES (submits a bogus proof) is rejected -> still 0
    assert not guard.challenge("sybil0", "s0", b"n", b"bogus-response-bytes")
    assert guard.weight("sybil0") == 0


def test_pow_gate_blocks_unminted_identities():
    commits = {"s0": b"content-of-s0" * 20}
    guard = SybilGuard(commits, difficulty=8)
    # even after proving storage, weight is 0 without a valid PoW identity
    _prove(guard, "cheapsybil", "s0")
    assert not guard.admit("cheapsybil", pow_nonce=None)
    assert guard.weight("cheapsybil") == 0
    # a peer that paid the PoW cost is counted
    nonce, _ = mint_identity("worker", difficulty=8)
    assert guard.admit("worker", pow_nonce=nonce)
    _prove(guard, "worker", "s0")
    assert guard.weight("worker") == 1


def test_targeted_quorum_capture_is_the_honest_hole():
    # HONEST LIMIT: storage-binding does NOT stop a targeted attack on ONE small
    # shard's quorum — the attacker really stores that one shard on many cheap
    # identities, so each proves possession legitimately.
    commits = {"hot": b"small-hot-shard"}   # small: cheap to store many times
    guard = SybilGuard(commits)             # storage-only (difficulty 0)
    _prove(guard, "honest", "hot")
    for sy in ("a", "b"):                   # attacker stores the same small shard twice
        assert _prove(guard, sy, "hot")
    # attacker holds 2 of 3 proven replicas -> controls quorum despite storage-binding
    assert guard.quorum_controlled_by(["a", "b"], "hot")
    # this is why layer 2 (PoW/stake) or placement diversity is still needed here.
