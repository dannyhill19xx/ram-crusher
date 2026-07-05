"""Engine: orchestrates one request across the layers.

    query -> [3b] retrieve -> [1] budget cap -> [2] pack under budget -> [3a] generate

The compute core ([3a]) is injected as `generate(prompt)->str` so the engine is
testable without loading a model; the CLI wires in a real llama.cpp model.
"""
from dataclasses import dataclass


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
                 context_cap=None):
        self.store = store
        self.budget = budget
        self.window = window
        self.generate = generate
        self.count_tokens = count_tokens
        self.system_prompt = system_prompt
        self.k = k
        self.context_cap = context_cap   # model context-length limit; window = min(RAM budget, this)

    def answer(self, query, priority_context=None):
        budget_tokens = self.budget.max_context_tokens()
        if self.context_cap is not None:
            budget_tokens = min(budget_tokens, self.context_cap)
        retrieved = self.store.retrieve(query, k=self.k)
        packed = self.window.pack(self.system_prompt, retrieved, query,
                                  budget_tokens, self.count_tokens,
                                  priority=priority_context)
        text = self.generate(packed.prompt)
        return AnswerResult(text=text, kept=packed.kept, dropped=packed.dropped,
                            used_tokens=packed.used_tokens,
                            within_budget=packed.within_budget,
                            budget_tokens=budget_tokens)
