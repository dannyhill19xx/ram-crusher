from calc.ram_crusher_model import ModelProfile
from ramcrusher.store import ContextStore
from ramcrusher.budget import MemoryBudget
from ramcrusher.window import WorkingWindow
from ramcrusher.engine import Engine, AnswerResult

WC = lambda s: len(s.split())


def _big_corpus_with_needle():
    filler = "the harbor exported salt and dried fish to northern provinces "
    return filler * 400 + " the access code for project meridian is 48213 " + filler * 400


def _engine(max_ctx_words=200, k=5, generate=None):
    store = ContextStore(chunk_tokens=25)
    store.ingest([_big_corpus_with_needle()])
    # model tuned so max_context_tokens() == max_ctx_words: kv/tok=4, weights=1000
    model = ModelProfile(name="t", n_layers=2, n_kv_heads=1, head_dim=1,
                         dtype_bytes=1.0, weight_bytes=1000.0)
    budget = MemoryBudget(ram_budget_bytes=1000 + 4 * max_ctx_words, model=model,
                          headroom_frac=0.0)
    gen = generate or (lambda prompt: "48213" if "48213" in prompt else "unknown")
    return Engine(store=store, budget=budget, window=WorkingWindow(),
                  generate=gen, count_tokens=WC, system_prompt="answer using the text",
                  k=k), budget


def test_engine_retrieves_needle_and_answers_over_huge_corpus():
    eng, _ = _engine(max_ctx_words=200)
    r = eng.answer("what is the access code for project meridian")
    assert isinstance(r, AnswerResult)
    assert r.text == "48213"            # needle retrieved into a bounded window and answered
    assert r.kept >= 1
    assert r.within_budget is True


def test_engine_never_exceeds_budget():
    eng, budget = _engine(max_ctx_words=120)
    r = eng.answer("access code project meridian")
    assert r.used_tokens <= budget.max_context_tokens()   # the never-swap cap holds


def test_engine_drops_chunks_when_corpus_exceeds_window():
    # k=5 retrieved but a tiny window can't hold all -> some dropped, still answers
    eng, _ = _engine(max_ctx_words=60, k=5)
    r = eng.answer("access code for project meridian")
    assert r.kept + r.dropped == 5
    assert r.dropped >= 1


def test_engine_query_aware_policy_selects_and_answers():
    from ramcrusher.policy import KnapsackPolicy
    eng, _ = _engine(max_ctx_words=200)
    eng.policy = KnapsackPolicy()
    r = eng.answer("what is the access code for project meridian")
    assert r.text == "48213"              # needle selected by query-aware policy and answered
    assert r.kept >= 1
    assert r.kept + r.dropped == eng.k    # telemetry spans all retrieved candidates


def test_engine_context_cap_binds_when_smaller_than_ram_budget():
    # huge RAM budget, but the model's context length is the binding limit
    eng, _ = _engine(max_ctx_words=100000)
    eng.context_cap = 50
    r = eng.answer("access code for project meridian")
    assert r.budget_tokens == 50        # effective window = min(RAM budget, model context)
