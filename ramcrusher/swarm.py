"""Swarm placement: consistent-hash ring for a distributed RAM Crusher.

A swarm of cheap nodes pools memory+compute (the only honest way to add FLOP/s
beyond one box — see SWARM.md). This ring decides WHICH node owns which
chunk/KV-shard, with the consistent-hashing property that adding/removing a node
rehomes only ~1/N of the keys (minimal disruption under churn — essential when
nodes are unreliable consumer machines).

Pure stdlib. The network transport itself is out of scope here; this is the
placement/routing layer that sits above it.
"""
import bisect
import hashlib


class ConsistentHashRing:
    def __init__(self, nodes=(), vnodes=128):
        self.vnodes = vnodes
        self._ring = {}          # ring position -> node
        self._sorted = []        # sorted ring positions
        self._nodes = set()
        for n in nodes:
            self.add_node(n)

    @staticmethod
    def _hash(s):
        return int(hashlib.sha1(s.encode()).hexdigest()[:16], 16)

    def add_node(self, node):
        if node in self._nodes:
            return
        self._nodes.add(node)
        for i in range(self.vnodes):
            self._ring[self._hash(f"{node}#{i}")] = node
        self._sorted = sorted(self._ring)

    def remove_node(self, node):
        if node not in self._nodes:
            return
        self._nodes.discard(node)
        for i in range(self.vnodes):
            self._ring.pop(self._hash(f"{node}#{i}"), None)
        self._sorted = sorted(self._ring)

    def route(self, key):
        """Return the node that owns `key` (first vnode clockwise on the ring)."""
        if not self._sorted:
            raise ValueError("empty ring: no nodes")
        idx = bisect.bisect(self._sorted, self._hash(key)) % len(self._sorted)
        return self._ring[self._sorted[idx]]

    def replicas(self, key, n):
        """Return up to `n` DISTINCT nodes owning `key`: the primary (route) plus
        the next distinct physical nodes clockwise. Capped at the node count."""
        if not self._sorted:
            raise ValueError("empty ring: no nodes")
        m = len(self._sorted)
        start = bisect.bisect(self._sorted, self._hash(key)) % m
        out, seen = [], set()
        for j in range(m):
            node = self._ring[self._sorted[(start + j) % m]]
            if node not in seen:
                seen.add(node)
                out.append(node)
                if len(out) == n:
                    break
        return out

    def replicas_diverse(self, key, n, classof):
        """Like `replicas`, but place the `n` replicas on `n` DISTINCT network-independence
        classes (via `classof(node)->class`, see ramcrusher.placement): clockwise walk that
        SKIPS any candidate whose class is already represented, so a shard's replicas can't
        all land in one subnet/co-located group (the targeted-Sybil defense, SWARM.md §5).
        If the ring has fewer than `n` distinct classes, fill remaining slots with the next
        distinct nodes and report how many classes were missing.
        Returns (nodes, diversity_deficit)."""
        if not self._sorted:
            raise ValueError("empty ring: no nodes")
        m = len(self._sorted)
        start = bisect.bisect(self._sorted, self._hash(key)) % m
        out, seen_nodes, seen_class = [], set(), set()
        for j in range(m):                              # pass 1: one node per distinct class
            node = self._ring[self._sorted[(start + j) % m]]
            if node in seen_nodes:
                continue
            cls = classof(node)
            if cls in seen_class:
                continue
            seen_nodes.add(node); seen_class.add(cls); out.append(node)
            if len(out) == n:
                return out, 0
        for j in range(m):                              # pass 2: not enough classes -> fill distinct nodes
            node = self._ring[self._sorted[(start + j) % m]]
            if node not in seen_nodes:
                seen_nodes.add(node); out.append(node)
                if len(out) == n:
                    break
        return out, max(0, n - len(seen_class))

    def nodes(self):
        return sorted(self._nodes)


def place_replicated(shard_ids, ring, replication=2):
    """Assign each shard to `replication` distinct nodes (primary + replicas).
    Returns node -> [shard_ids]. Under churn, only the affected shards rehome."""
    placement = {}
    for sid in shard_ids:
        for node in ring.replicas(sid, replication):
            placement.setdefault(node, []).append(sid)
    return placement
