"""[2] WorkingWindow: relevance-ranked packing under the budget.

MVP stand-in for query-aware KV selection: given retrieved chunks (already
ranked by relevance) and a token budget from [1] MemoryBudget, keep the
highest-ranked chunks that fit and DROP the rest. Relevance rank IS the
eviction policy here; v1 replaces this with query-aware page selection over
offloaded KV.
"""
from dataclasses import dataclass


@dataclass
class PackResult:
    prompt: str
    used_tokens: int
    kept: int
    dropped: int
    within_budget: bool


def _default_count(s):
    return len(s.split())


def assemble(system, priority, chunk_texts, query):
    """Join the window blocks: system + priority(memory) + selected chunks + query."""
    blocks = [system] + list(priority or []) + list(chunk_texts) + [query]
    return "\n\n".join(b for b in blocks if b)


class WorkingWindow:
    def pack(self, system, retrieved, query, budget_tokens, count_tokens=None, priority=None):
        count = count_tokens or _default_count
        reserve = count(system) + count(query)
        avail = budget_tokens - reserve
        remaining = avail

        # priority items (e.g. conversation memory) are packed FIRST, before retrieved chunks
        prio_texts = []
        for p in (priority or []):
            ct = count(p)
            if avail >= 0 and ct <= remaining:
                prio_texts.append(p)
                remaining -= ct

        kept_texts = []
        for c in retrieved:
            ct = count(c.text)
            if avail >= 0 and ct <= remaining:
                kept_texts.append(c.text)
                remaining -= ct
        kept = len(kept_texts)
        dropped = len(retrieved) - kept

        prompt = assemble(system, prio_texts, kept_texts, query)
        return PackResult(prompt=prompt, used_tokens=count(prompt), kept=kept,
                          dropped=dropped, within_budget=avail >= 0)
