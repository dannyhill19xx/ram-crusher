"""Swarm result-honesty: spot-check probes + peer reputation (SWARM.md §5).

Signing ([net.py]) stops fabrication/tampering; it does NOT stop a peer
*withholding* its best hit or *inflating scores*. The research-recommended
cheapest defense (Sarmenta credibility / BOINC adaptive replication / Petals
validators) uses the fact that retrieval gives FREE ground truth: the coordinator
plants known-answer "needle" probe queries, checks each peer's answer, and
derates peers that fail. Pure + testable; the transport wiring lives in net.py.
"""


class PeerReputation:
    """Per-peer credibility as an EMA of probe pass/fail; used to down-weight
    (or drop) hits from unreliable peers. Optimistic default (new peers trusted)."""

    def __init__(self, alpha=0.7, threshold=0.5):
        self.alpha = alpha            # weight on prior credibility (higher = slower to change)
        self.threshold = threshold
        self._cred = {}

    def record(self, peer, passed):
        prior = self._cred.get(peer, 1.0)
        self._cred[peer] = self.alpha * prior + (1.0 - self.alpha) * (1.0 if passed else 0.0)

    def weight(self, peer):
        return self._cred.get(peer, 1.0)

    def trusted(self, peer):
        return self.weight(peer) >= self.threshold


class ProbeBook:
    """Known-answer probes: (query, expected_value). The coordinator holds the
    ground truth (it planted these) and checks whether a peer returns it."""

    def __init__(self, probes):
        self.probes = list(probes)   # list of (query, expected_value)

    def pick(self, i):
        return self.probes[i % len(self.probes)]

    def check(self, returned_texts, expected):
        """Passes iff some returned hit actually contains the expected value —
        catches fabrication (wrong value) AND withholding (nothing returned)."""
        e = str(expected)
        return any(e in (t or "") for t in returned_texts)
