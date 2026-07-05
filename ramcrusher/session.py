"""Multi-turn session: budget-aware conversation memory.

Keeps a rolling window of recent turns and injects them as PRIORITY context
(packed before retrieved chunks, [2]). When the running conversation would
exceed the budget, the oldest turns fall out of the max_history_turns window —
conversation memory is itself managed under the never-swap budget.
"""
from dataclasses import dataclass


@dataclass
class Turn:
    q: str
    a: str


class Session:
    def __init__(self, engine, max_history_turns=6):
        self.engine = engine
        self.max_history_turns = max_history_turns
        self.history = []

    def _recent(self):
        turns = self.history[-self.max_history_turns:] if self.max_history_turns else []
        return [f"Earlier — Q: {t.q} A: {t.a}" for t in turns]

    def ask(self, query):
        r = self.engine.answer(query, priority_context=self._recent())
        self.history.append(Turn(q=query, a=r.text))
        return r.text
