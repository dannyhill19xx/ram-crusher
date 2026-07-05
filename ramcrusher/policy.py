"""[2] Selection policy: query-aware, budget-optimal choice of what to keep hot.

This is the algorithmic core of v1's [2] layer — deciding *which* units to load
under a fixed budget (the Pontryagin/Kantorovich mapping from FEASIBILITY §4).

NOTE — deferred to the native core: the physical piece of v1 ([2] operating
*over offloaded KV blocks* on NVMe, Quest/InfLLM-style top-k page loading, and
[1] KV tiering/reuse) requires attention internals not reachable through
llama-cpp-python. Here the same selection logic is applied at the chunk level;
the native port applies it at the KV-page level. Same policy, different unit.
"""
from dataclasses import dataclass


@dataclass
class Candidate:
    text: str
    tokens: int
    score: float
    fetch_cost: float = 0.0        # network cost to fetch (0 = local; >0 = over the wire)


@dataclass
class Selection:
    kept: list
    dropped: list
    used_tokens: int
    used_net: float = 0.0


class GreedyRankPolicy:
    """Baseline (the MVP behaviour): take candidates in score order, keep while they fit."""

    def select(self, candidates, budget):
        kept, used = [], 0
        for c in sorted(candidates, key=lambda x: x.score, reverse=True):
            if used + c.tokens <= budget:
                kept.append(c); used += c.tokens
        kept_ids = {id(c) for c in kept}
        return Selection(kept=kept, dropped=[c for c in candidates if id(c) not in kept_ids],
                         used_tokens=used)


class KnapsackPolicy:
    """Query-aware, budget-optimal selection: maximize total relevance under the
    token budget (and an optional NETWORK-cost budget). Density-greedy over an
    effective cost `tokens + net_weight*fetch_cost` — so at equal relevance a
    LOCAL item (fetch_cost 0) outranks a REMOTE one (you don't pay an RTT for what
    you already have), and `net_budget` caps how much you pull over the wire. The
    network is the most expensive tier, so this is exactly where selection matters
    most (SWARM.md §3). Backward compatible: no fetch_cost + net_budget=None ==
    plain token-only knapsack."""

    def __init__(self, net_budget=None, net_weight=1.0):
        self.net_budget = net_budget
        self.net_weight = net_weight

    def _eff_cost(self, c):
        return c.tokens + self.net_weight * c.fetch_cost

    def select(self, candidates, budget):
        ranked = sorted(candidates,
                        key=lambda c: (c.score / self._eff_cost(c) if self._eff_cost(c) else float("inf")),
                        reverse=True)
        kept, used, used_net = [], 0, 0.0
        for c in ranked:
            if used + c.tokens > budget:
                continue
            if self.net_budget is not None and used_net + c.fetch_cost > self.net_budget:
                continue
            kept.append(c); used += c.tokens; used_net += c.fetch_cost
        kept_ids = {id(c) for c in kept}
        return Selection(kept=kept, dropped=[c for c in candidates if id(c) not in kept_ids],
                         used_tokens=used, used_net=used_net)
