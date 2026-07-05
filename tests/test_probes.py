from ramcrusher.probes import build_corpus, multineedle_corpus

FILLER = "the harbor exported salt and dried fish to northern provinces "


def test_build_corpus_inserts_at_depths_in_order():
    c = build_corpus(FILLER, [("ALPHA MARK", 0.1), ("OMEGA MARK", 0.9)], target_words=200)
    assert "ALPHA MARK" in c and "OMEGA MARK" in c
    assert c.index("ALPHA MARK") < c.index("OMEGA MARK")   # earlier depth appears earlier


def test_multineedle_corpus_contains_all_values():
    needles = {"aurora": 111, "borealis": 222, "cyclone": 333}
    c = multineedle_corpus(needles, FILLER, target_words=400)
    for v in needles.values():
        assert str(v) in c
    for k in needles:
        assert k in c


from ramcrusher.probes import grade_multineedle, grade_number_only


def test_grade_multineedle_fraction_found():
    needles = {"a": 111, "b": 222, "c": 333}
    assert grade_multineedle("the codes are 111 and 333", needles) == 2 / 3
    assert grade_multineedle("nothing here", needles) == 0.0
    assert grade_multineedle("111, 222, 333", needles) == 1.0


def test_grade_number_only_instruction():
    assert grade_number_only("48213") is True
    assert grade_number_only("  48213. ") is True          # trailing punctuation/space tolerated
    assert grade_number_only("The access code is 48213.") is False   # disobeyed "number only"


from calc.ram_crusher_model import ModelProfile
from ramcrusher.store import ContextStore
from ramcrusher.budget import MemoryBudget
from ramcrusher.window import WorkingWindow
from ramcrusher.engine import Engine
from ramcrusher.probes import run_multineedle


def _engine(max_ctx_words, k, generate):
    model = ModelProfile(name="t", n_layers=2, n_kv_heads=1, head_dim=1,
                         dtype_bytes=1.0, weight_bytes=0.0)
    budget = MemoryBudget(ram_budget_bytes=4 * max_ctx_words, model=model, headroom_frac=0.0)
    return Engine(store=ContextStore(chunk_tokens=25, overlap=5), budget=budget,
                  window=WorkingWindow(), generate=generate,
                  count_tokens=lambda s: len(s.split()), k=k,
                  system_prompt="answer using the text")


def test_run_multineedle_recall_higher_with_more_budget():
    needles = {"aurora": 111, "borealis": 222, "cyclone": 333}
    gen = lambda prompt: prompt                      # echo the packed window -> grade what survived
    big = _engine(max_ctx_words=100000, k=12, generate=gen)
    small = _engine(max_ctx_words=40, k=1, generate=gen)
    r_big = run_multineedle(big, needles, target_words=1500)
    r_small = run_multineedle(small, needles, target_words=1500)
    assert r_big >= r_small                          # a tighter budget can only drop needles
    assert 0.0 <= r_small <= r_big <= 1.0
