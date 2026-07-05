"""Engine: orchestrates one request across the layers.

    query -> [3b] retrieve -> [1] budget cap -> [2] pack under budget -> [3a] generate

The compute core ([3a]) is injected as `generate(prompt)->str` so the engine is
testable without loading a model; the CLI wires in a real llama.cpp model.
"""
from dataclasses import dataclass

from ramcrusher.window import assemble
from ramcrusher.policy import Candidate


@dataclass
class AnswerResult:
    text: str
    kept: int
    dropped: int
    used_tokens: int
    within_budget: bool
    budget_tokens: int


class Engine:
    def __init__(self, store, budget, window, generate, count_tokens=None,
                 system_prompt="Answer the question using only the text.", k=5,
                 context_cap=None, policy=None):
        self.store = store
        self.budget = budget
        self.window = window
        self.generate = generate
        self.count_tokens = count_tokens
        self.system_prompt = system_prompt
        self.k = k
        self.context_cap = context_cap   # model context-length limit; window = min(RAM budget, this)
        self.policy = policy             # [2] query-aware selection; None -> rank-greedy via window

    def _budget_tokens(self):
        b = self.budget.max_context_tokens()
        return min(b, self.context_cap) if self.context_cap is not None else b

    def answer(self, query, priority_context=None):
        budget_tokens = self._budget_tokens()
        if self.policy is not None:
            return self._answer_query_aware(query, priority_context, budget_tokens)
        retrieved = self.store.retrieve(query, k=self.k)
        packed = self.window.pack(self.system_prompt, retrieved, query,
                                  budget_tokens, self.count_tokens,
                                  priority=priority_context)
        text = self.generate(packed.prompt)
        return AnswerResult(text=text, kept=packed.kept, dropped=packed.dropped,
                            used_tokens=packed.used_tokens,
                            within_budget=packed.within_budget,
                            budget_tokens=budget_tokens)

    def _answer_query_aware(self, query, priority_context, budget_tokens):
        count = self.count_tokens or (lambda s: len(s.split()))
        priority = list(priority_context or [])
        reserve = count(self.system_prompt) + count(query) + sum(count(p) for p in priority)
        scored = self.store.retrieve_scored(query, k=self.k)
        candidates = [Candidate(text=c.text, tokens=count(c.text), score=s,
                                fetch_cost=getattr(c, "fetch_cost", 0.0))   # 0 for local chunks
                      for c, s in scored]
        sel = self.policy.select(candidates, budget=max(0, budget_tokens - reserve))
        prompt = assemble(self.system_prompt, priority, [c.text for c in sel.kept], query)
        text = self.generate(prompt)
        return AnswerResult(text=text, kept=len(sel.kept), dropped=len(sel.dropped),
                            used_tokens=count(prompt),
                            within_budget=(budget_tokens - reserve) >= 0,
                            budget_tokens=budget_tokens)
