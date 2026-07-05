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

    def nodes(self):
        return sorted(self._nodes)
