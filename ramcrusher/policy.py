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


@dataclass
class Selection:
    kept: list
    dropped: list
    used_tokens: int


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
    token budget. Density-greedy (score/token) approximation — the standard,
    near-optimal choice; it beats rank-greedy when a high-score item would
    crowd out several higher-density ones."""

    def select(self, candidates, budget):
        ranked = sorted(candidates, key=lambda c: (c.score / c.tokens if c.tokens else float("inf")),
                        reverse=True)
        kept, used = [], 0
        for c in ranked:
            if used + c.tokens <= budget:
                kept.append(c); used += c.tokens
        kept_ids = {id(c) for c in kept}
        return Selection(kept=kept, dropped=[c for c in candidates if id(c) not in kept_ids],
                         used_tokens=used)
