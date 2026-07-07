"""Measure the Sybil-cost layers (ramcrusher/sybil.py, SWARM.md §5) — what each
layer costs the attacker vs the defender, and precisely what it does NOT stop.

Sybil is UNSOLVED in permissionless swarms; this quantifies the cost each layer
imposes so the residual is honest, not hand-waved. Pure stdlib, runs in seconds.
"""
import time

from ramcrusher.sybil import (
    mint_identity, verify_identity,
    possession_response, SybilGuard,
)


def measure_pow_asymmetry():
    print("=== Layer 2: proof-of-work identity — attacker/defender cost asymmetry ===")
    print(f"  {'difficulty':>10} {'mint hashes':>12} {'mint ms':>9} {'verify ms':>10} {'attacker/defender':>18}")
    for diff in (8, 12, 16, 20):
        t0 = time.time()
        nonce, iters = mint_identity("attacker-node", difficulty=diff)
        mint_ms = 1000 * (time.time() - t0)
        # verify: average over many so the timer resolves the O(1) cost
        reps = 20000
        t1 = time.time()
        for _ in range(reps):
            verify_identity("attacker-node", nonce, diff)
        ver_ms = 1000 * (time.time() - t1) / reps
        ratio = mint_ms / ver_ms if ver_ms else float("inf")
        print(f"  {diff:>10} {iters:>12} {mint_ms:>9.1f} {ver_ms:>10.5f} {ratio:>17.0f}x")
    print("  -> minting is exponential in difficulty; verifying is one hash (flat).")
    print("     But PoW BURNS the very CPU we want for inference, and a botnet/ASIC")
    print("     resets the asymmetry — so it is the LAST resort, not the primary layer.\n")


def measure_storage_binding():
    print("=== Layer 1: proof-of-possession — influence bounded by REAL stored bytes ===")
    # a corpus of 200 shards; commitments known at trusted ingest
    commits = {f"s{i}": (f"canonical-shard-{i}-" * 60).encode() for i in range(200)}
    guard = SybilGuard(commits)   # storage-only (PoW gate off)

    def prove(peer, shard):
        nonce = f"chal-{peer}-{shard}".encode()
        return guard.challenge(peer, shard, nonce, possession_response(commits[shard], nonce))

    # honest node stores 40 shards and proves them
    honest_shards = [f"s{i}" for i in range(40)]
    for s in honest_shards:
        prove("honest", s)

    # a Sybil FLEET: 1000 fresh identities that store NOTHING (fake capacity)
    fleet = [f"sybil-{i}" for i in range(1000)]
    fleet_weight = sum(guard.weight(p) for p in fleet)   # each proves nothing
    print(f"  honest node (stored 40 shards)      -> influence weight = {guard.weight('honest')}")
    print(f"  1000 fake-capacity Sybils (store 0) -> total influence weight = {fleet_weight}")
    print("  -> a free identity buys ZERO influence; to wield weight you must store real bytes.")
    print("     Cost to match the honest node = actually store 40 shards' bytes (real resource).\n")

    print("=== HONEST HOLE: a TARGETED attack on one small shard's quorum ===")
    hot = {"hot": b"small-hot-shard-payload"}   # small -> cheap to store many copies
    g2 = SybilGuard(hot)

    def prove2(peer):
        nonce = f"c-{peer}".encode()
        return g2.challenge(peer, "hot", nonce, possession_response(hot["hot"], nonce))

    prove2("honest-replica")
    attackers = [f"vm-{i}" for i in range(4)]   # 4 cheap VMs each really store the small shard
    for a in attackers:
        prove2(a)
    controlled = g2.quorum_controlled_by(attackers, "hot")
    print(f"  4 cheap VMs each legitimately store the SAME small shard -> all prove possession.")
    print(f"  attacker controls quorum of 'hot'? {controlled}  (5 proven replicas, attacker holds 4)")
    print("  -> storage-binding does NOT stop this: the bytes are small and really stored.")
    print("     Closing it needs layer 2 (PoW/stake per identity) or placement diversity")
    print("     (replicas on distinct network identities/ASNs — the ring already spreads them).\n")


def measure_layered():
    print("=== Layers compose: PoW gate + storage binding ===")
    commits = {"hot": b"small-hot-shard-payload"}
    guard = SybilGuard(commits, difficulty=14)   # now each identity must pay PoW

    def prove(peer):
        nonce = f"c-{peer}".encode()
        return guard.challenge(peer, "hot", nonce, possession_response(commits["hot"], nonce))

    # honest replica pays PoW once
    t0 = time.time()
    hn, _ = mint_identity("honest-replica", 14)
    honest_cost = time.time() - t0
    guard.admit("honest-replica", hn)
    prove("honest-replica")

    # attacker must now pay PoW for EACH of the 4 VMs
    t1 = time.time()
    for a in [f"vm-{i}" for i in range(4)]:
        na, _ = mint_identity(a, 14)
        guard.admit(a, na)
        prove(a)
    attacker_cost = time.time() - t1

    controlled = guard.quorum_controlled_by([f"vm-{i}" for i in range(4)], "hot")
    print(f"  honest replica PoW cost   : {honest_cost*1000:>7.0f} ms (paid once)")
    print(f"  attacker PoW cost (4 VMs) : {attacker_cost*1000:>7.0f} ms (paid PER identity)")
    print(f"  attacker still controls quorum? {controlled} — but now at {attacker_cost/honest_cost:.1f}x the honest cost.")
    print("  -> PoW makes the targeted attack COST-linear in #identities. It doesn't PREVENT")
    print("     it (a funded/ASIC attacker still wins), but a free/cheap Sybil no longer does.\n")


def main():
    measure_pow_asymmetry()
    measure_storage_binding()
    measure_layered()
    print("READ (honest — Sybil is NOT solved; this quantifies the cost layers):")
    print("  - Storage-binding (layer 1) is the ALIGNED primary defense: influence is bounded")
    print("    by real bytes stored (a useful resource), so a free Sybil fleet buys nothing and")
    print("    no CPU is wasted. Hole: a small shard can be really stored on many cheap VMs.")
    print("  - PoW (layer 2) closes the targeted case by pricing each identity, but burns the")
    print("    inference CPU and falls to a botnet/ASIC — a last resort, not the mission's tool.")
    print("  - Placement diversity (layer 3, ring-provided) raises the targeted bar without CPU.")
    print("  - Reputation/probes (reputation.py) are the orthogonal REACTIVE layer.")
    print("  - Residual: a well-funded attacker with real storage + honest probe answers is")
    print("    indistinguishable from a legitimate large contributor — which no permissionless")
    print("    system fully solves. RAM Crusher's contribution is to make the CHEAP Sybil buy")
    print("    nothing and to price the rest, not to claim a solution.")


if __name__ == "__main__":
    main()
