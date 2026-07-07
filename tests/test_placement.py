"""Diversity-Gated Quorum: network-independence classes + diverse placement +
class-discounted quorum (ramcrusher/placement.py, swarm.py, sybil.py; SWARM.md §5).
Locks the targeted-Sybil FIX and the honest residual."""
from ramcrusher.placement import NodeMeta, independence_classes, classof_map, subnet24
from ramcrusher.swarm import ConsistentHashRing
from ramcrusher.sybil import SybilGuard, possession_response


# ---- independence classes ----
def test_same_subnet_collapses_to_one_class():
    metas = [NodeMeta("a", "10.0.5.1"), NodeMeta("b", "10.0.5.2"), NodeMeta("c", "10.0.5.9")]
    cls = independence_classes(metas)
    assert cls["a"] == cls["b"] == cls["c"]           # same /24 -> one class


def test_distinct_subnet_and_rtt_are_distinct_classes():
    metas = [NodeMeta("a", "10.0.5.1", "AS1", (10.0, 40.0, 80.0)),
             NodeMeta("b", "10.9.9.1", "AS2", (55.0, 12.0, 70.0))]
    cls = independence_classes(metas)
    assert cls["a"] != cls["b"]                       # genuinely diverse -> distinct


def test_rtt_colocation_merges_despite_distinct_asn():
    # attacker claims two different ASNs/subnets but the VMs are physically co-located,
    # so their landmark-RTT vectors are near-identical -> merged into ONE class.
    metas = [NodeMeta("vm1", "1.2.3.4", "AS100", (20.0, 50.0, 90.0)),
             NodeMeta("vm2", "5.6.7.8", "AS200", (20.4, 49.7, 90.3))]
    cls = independence_classes(metas, rtt_eps=5.0)
    assert cls["vm1"] == cls["vm2"]                   # RTT co-location beats ASN spoofing


def test_subnet24():
    assert subnet24("192.168.1.55") == "192.168.1"


# ---- diverse placement on the ring ----
def test_replicas_diverse_spans_distinct_classes():
    # 6 nodes in 3 subnets (2 each); ask for 3 replicas -> 3 distinct classes, 0 deficit
    metas = [NodeMeta(f"n{i}", f"10.0.{i//2}.{i}") for i in range(6)]
    classof = classof_map(metas)
    ring = ConsistentHashRing([m.node_id for m in metas], vnodes=64)
    nodes, deficit = ring.replicas_diverse("shardX", 3, classof)
    assert deficit == 0
    assert len({classof(n) for n in nodes}) == 3      # all distinct classes


def test_replicas_diverse_reports_deficit_when_too_few_classes():
    # only 2 distinct classes exist but we ask for 3 replicas -> deficit 1
    metas = [NodeMeta("a", "10.0.0.1"), NodeMeta("b", "10.0.0.2"),
             NodeMeta("c", "10.9.0.1"), NodeMeta("d", "10.9.0.2")]
    classof = classof_map(metas)
    ring = ConsistentHashRing([m.node_id for m in metas], vnodes=64)
    nodes, deficit = ring.replicas_diverse("shardY", 3, classof)
    assert deficit == 1
    assert len({classof(n) for n in nodes}) == 2


# ---- diversity-discounted quorum: the fix + the residual ----
def _guard_with(shard, peers):
    guard = SybilGuard({shard: b"small-hot-shard-payload"})
    for p in peers:
        nonce = f"c-{p}".encode()
        assert guard.challenge(p, shard, nonce, possession_response(guard.commitments[shard], nonce))
    return guard


def test_same_subnet_clone_fleet_no_longer_captures_quorum():
    # THE FIX for tests/test_sybil.py::test_targeted_quorum_capture_is_the_honest_hole:
    # 4 attacker VMs on ONE subnet + 1 honest replica on another.
    attackers = ["vm0", "vm1", "vm2", "vm3"]
    metas = [NodeMeta("honest", "203.0.5.1")] + [NodeMeta(v, f"198.51.100.{i}") for i, v in enumerate(attackers)]
    classof = classof_map(metas)
    guard = _guard_with("hot", ["honest"] + attackers)
    # OLD raw-identity rule: attacker captures (4 of 5 proven replicas)
    assert guard.quorum_controlled_by(attackers, "hot")
    # NEW diversity-gated rule: the 4 VMs collapse to ONE class -> 1 attacker class vs
    # 2 total classes -> NOT a strict majority -> capture defeated.
    assert not guard.quorum_controlled_by_diverse(attackers, "hot", classof)


def test_genuinely_diverse_attacker_still_captures_the_honest_residual():
    # attacker RENTS 3 genuinely-independent VMs (distinct subnets AND RTT) vs 2 honest.
    attackers = ["r0", "r1", "r2"]
    metas = [NodeMeta("h0", "203.0.1.1", "AS1", (10., 40., 80.)),
             NodeMeta("h1", "203.0.2.1", "AS2", (50., 15., 70.)),
             NodeMeta("r0", "45.10.1.1", "AS3", (90., 90., 10.)),
             NodeMeta("r1", "77.20.2.1", "AS4", (12., 88., 55.)),
             NodeMeta("r2", "88.30.3.1", "AS5", (60., 20., 33.))]
    classof = classof_map(metas)
    guard = _guard_with("hot", ["h0", "h1"] + attackers)
    # 3 attacker classes vs 5 total -> strict majority -> captures. The residual: real
    # diversity is a rentable resource; DGQ raises the cost, doesn't make it infinite.
    assert guard.quorum_controlled_by_diverse(attackers, "hot", classof)


def test_rtt_colocated_fake_diversity_is_defeated_in_quorum():
    # attacker claims 3 distinct subnets but all VMs are co-located (same RTT) -> 1 class.
    attackers = ["f0", "f1", "f2"]
    metas = [NodeMeta("h0", "203.0.1.1", "AS1", (10., 40., 80.)),
             NodeMeta("h1", "203.0.2.1", "AS2", (50., 15., 70.)),
             NodeMeta("f0", "45.10.1.1", "AS3", (30., 30., 30.)),
             NodeMeta("f1", "77.20.2.1", "AS4", (30.2, 29.8, 30.1)),
             NodeMeta("f2", "88.30.3.1", "AS5", (29.9, 30.1, 29.7))]
    classof = classof_map(metas)
    guard = _guard_with("hot", ["h0", "h1"] + attackers)
    assert not guard.quorum_controlled_by_diverse(attackers, "hot", classof)   # collapse to 1 class
