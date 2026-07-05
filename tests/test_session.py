from calc.ram_crusher_model import ModelProfile
from ramcrusher.store import ContextStore
from ramcrusher.budget import MemoryBudget
from ramcrusher.window import WorkingWindow
from ramcrusher.engine import Engine
from ramcrusher.session import Session

WC = lambda s: len(s.split())


def _session(max_history_turns=2):
    store = ContextStore(chunk_tokens=20)
    store.ingest(["the harbor exported salt and dried fish to northern provinces " * 20])
    model = ModelProfile(name="t", n_layers=2, n_kv_heads=1, head_dim=1,
                         dtype_bytes=1.0, weight_bytes=0.0)
    budget = MemoryBudget(ram_budget_bytes=4 * 5000, model=model, headroom_frac=0.0)
    prompts = []
    def gen(prompt):                # record the prompt, return a SHORT answer (no nesting)
        prompts.append(prompt)
        return "ok"
    eng = Engine(store=store, budget=budget, window=WorkingWindow(),
                 generate=gen, count_tokens=WC, k=3, system_prompt="sys")
    return Session(eng, max_history_turns=max_history_turns), prompts


def test_session_carries_history_into_later_turn():
    s, prompts = _session()
    s.ask("first question about the harbor")
    s.ask("second question")
    assert "first question about the harbor" in prompts[-1]   # prior turn carried as memory
    assert len(s.history) == 2


def test_session_bounds_history_to_max_turns():
    s, prompts = _session(max_history_turns=1)
    s.ask("alpha turn one")
    s.ask("bravo turn two")
    s.ask("charlie turn three")
    assert "bravo turn two" in prompts[-1]        # most recent kept
    assert "alpha turn one" not in prompts[-1]     # oldest evicted beyond the history window
    assert len(s.history) == 3
