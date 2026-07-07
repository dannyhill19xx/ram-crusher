"""Network-independence classes for the swarm's targeted-Sybil defense (SWARM.md §5).

The measured hole (tests/test_sybil.py::test_targeted_quorum_capture_is_the_honest_hole):
storage-binding stops a fake-capacity fleet, but an attacker who cheaply and LEGITIMATELY
stores one small shard on many VMs proves possession on each and captures that shard's
replica quorum. The fix is to stop counting raw identities and count NETWORK-INDEPENDENCE
CLASSES: same-subnet or physically co-located replicas collapse to ONE class, so cloning a
shard onto N same-host VMs yields NON-INCREASING quorum weight (the Game-of-Coding property,
arXiv:2410.05540, applied per-shard).

Two merge rules (a peer's class is its connected component under their union):
  - same /24 subnet  -> same class (network co-location; a /24 is one operator's block).
  - RTT-co-located   -> same class REGARDLESS of claimed ASN. Physical asymmetry: a node can
    ADD delay to look farther but cannot beat the speed of light to look closer, and cannot
    forge a coherent distinct RTT vector to EVERY landmark at once (Incentivizing Geographic
    Diversity, IOG/FC2026). So distinct-ASN-claiming but co-located VMs merge to one class.

HONEST RESIDUAL (unsolved, by design): a funded attacker renting GENUINELY distributed VMs
(distinct subnets AND distinct RTT vectors) buys real distinct classes — diversity is a
rentable resource, so Sybil cost is raised, not made infinite (Scarcity Is Not Enough,
arXiv:2605.29651; Seuken-Parkes impossibility, AAMAS'21). ASN is self-reported/coarse and a
single cloud tenant spans many ASNs, so we never use ASN to SPLIT (grant classes) — only
subnet+RTT to MERGE (deny them). Pure stdlib.
"""
from collections import namedtuple

# rtt_vector: latencies (ms) to a fixed ordered set of landmark peers; () if unmeasured.
NodeMeta = namedtuple("NodeMeta", "node_id ip asn rtt_vector")
NodeMeta.__new__.__defaults__ = ("0.0.0.0", None, ())


def subnet24(ip):
    """The /24 network of a dotted-quad IP (first three octets)."""
    parts = str(ip).split(".")
    return ".".join(parts[:3]) if len(parts) >= 3 else str(ip)


def _rtt_colocated(a, b, eps):
    """True if two landmark-RTT vectors are within eps ms on EVERY landmark — the
    signature of physical co-location (an attacker cannot look closer than the real
    path to all landmarks simultaneously)."""
    if not a or not b or len(a) != len(b):
        return False
    return all(abs(x - y) <= eps for x, y in zip(a, b))


def independence_classes(metas, rtt_eps=5.0):
    """Map each node_id -> its independence-class id (a representative node_id), where
    nodes are merged (same class) iff they share a /24 subnet OR are RTT-co-located.
    Union-find; O(n^2) RTT pass is fine for swarm sizes."""
    ids = [m.node_id for m in metas]
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    by_subnet = {}
    for m in metas:
        by_subnet.setdefault(subnet24(m.ip), []).append(m.node_id)
    for grp in by_subnet.values():                 # same /24 -> merge
        for other in grp[1:]:
            union(grp[0], other)

    for i in range(len(metas)):                    # RTT co-location -> merge (beats ASN spoof)
        for j in range(i + 1, len(metas)):
            if _rtt_colocated(metas[i].rtt_vector, metas[j].rtt_vector, rtt_eps):
                union(metas[i].node_id, metas[j].node_id)

    return {i: find(i) for i in ids}


def classof_map(metas, rtt_eps=5.0):
    """Convenience: return a classof(node_id)->class callable backed by the computed map."""
    cls = independence_classes(metas, rtt_eps)
    return lambda node_id: cls.get(node_id, node_id)
