"""Tests for the retrieval budget's UNIT.

Background (measured 2026-07-29): the packing budget was labelled "tokens" but spent in
whitespace words. On the Russian club corpus the Qwen2.5 tokenizer emits 3.22 tokens per
word, so `RAG_CONTEXT_TOKENS=448` admitted ~1441 real tokens and cost ~3.2x the intended
prefill. These tests pin the unit down so it cannot drift back silently.
"""
import pytest

from ramcrusher.store import ContextStore
from service import rag
from service.llm import resolve_budget_unit


class _Cfg:
    def __init__(self, budget_unit="exact", model_path=None):
        self.budget_unit = budget_unit
        self.model_path = model_path


def _store(texts, chunk_tokens=1000):
    """One chunk per doc: chunking is not under test here, costing is."""
    st = ContextStore(chunk_tokens=chunk_tokens, overlap=0)
    st.ingest_docs([{"text": t, "kind": "note", "ref_id": f"r{i}", "title": f"t{i}"}
                    for i, t in enumerate(texts)])
    return st


# --------------------------------------------------------------------- cost source selection

def test_word_unit_costs_whitespace_words():
    chunk = _store(["один два три четыре"]).chunks[0]
    assert rag._chunk_cost(chunk, None, None) == 4


def test_ratio_unit_scales_words():
    chunk = _store(["один два три четыре"]).chunks[0]
    assert rag._chunk_cost(chunk, None, 3.0) == 12


def test_ratio_unit_never_costs_zero():
    """A short chunk must still cost at least 1: a 0-cost item would let the knapsack take
    unbounded text for free."""
    chunk = _store(["и"]).chunks[0]
    assert rag._chunk_cost(chunk, None, 0.1) == 1


def test_exact_counter_wins_over_ratio():
    chunk = _store(["один два"]).chunks[0]
    assert rag._chunk_cost(chunk, lambda t: 99, 3.0) == 99


def test_exact_count_is_memoised_on_the_chunk():
    chunk = _store(["один два"]).chunks[0]
    calls = []

    def counter(text):
        calls.append(text)
        return 7

    assert rag._chunk_cost(chunk, counter, None) == 7
    assert rag._chunk_cost(chunk, counter, None) == 7
    assert len(calls) == 1                  # one tokenizer call per chunk, not per query
    assert chunk.n_tokens == 7


def test_fresh_chunk_starts_uncounted():
    assert _store(["текст"]).chunks[0].n_tokens is None


# --------------------------------------------------------------------- effect on packing

def _pack(store, budget, query="один", **kw):
    context, _links = rag.retrieve_and_pack(store, query, domain=[], fresh=False,
                                            budget_tokens=budget, retrieve_k=10,
                                            rerank_top=10, **kw)
    return context


def test_a_truthful_unit_admits_less_text_than_the_word_proxy():
    """The whole point: with a 3x-heavier real cost, the SAME budget keeps less context —
    which is what makes the number mean something for prefill."""
    texts = [f"один два три четыре пять шесть семь восемь девять десять номер{i}"
             for i in range(6)]
    store = _store(texts)
    words_ctx = _pack(store, 22)                                  # ~2 chunks at 11 words each
    exact_ctx = _pack(store, 22, token_count_fn=lambda t: len(t.split()) * 3)
    assert len(exact_ctx) < len(words_ctx)


def test_budget_is_respected_in_the_declared_unit():
    store = _store(["слово " * 10, "иное " * 10])
    counter = lambda t: len(t.split()) * 3           # 30 "tokens" per 10-word chunk
    whole = _pack(store, 30, query="слово", token_count_fn=counter)
    assert len(whole.split()) == 10                  # exactly one whole chunk fits at 30
    # At 29 the chunk no longer fits whole, so it is CLIPPED to the largest prefix that does
    # (9 words = 27 "tokens") rather than dropped -- see the clipping tests below.
    clipped = _pack(store, 29, query="слово", token_count_fn=counter)
    assert len(clipped.split()) == 9
    assert counter(clipped) <= 29


def test_zero_budget_yields_empty_context_not_an_error():
    assert _pack(_store(["один два три"]), 0) == ""


# --------------------------------------------------------------------- clip, don't annihilate

def test_oversized_relevant_chunk_is_clipped_not_dropped():
    """The failure this guards: at production defaults one chunk (256 words ~ 586 RU tokens)
    exceeds a 448-token budget, so a knapsack that drops oversized items returns an EMPTY
    context and the model abstains with the evidence right there."""
    store = _store(["один " * 200])
    ctx = _pack(store, 50, token_count_fn=lambda t: len(t.split()))
    assert ctx != ""
    assert len(ctx.split()) <= 50


def test_clipped_chunk_still_yields_a_link():
    store = _store(["один " * 200])
    _ctx, links = rag.retrieve_and_pack(store, "один", domain=[], fresh=False,
                                        budget_tokens=50, retrieve_k=10, rerank_top=10,
                                        token_count_fn=lambda t: len(t.split()))
    assert len(links) == 1 and links[0]["ref_id"] == "r0"


def test_clip_prefers_the_highest_scoring_candidate():
    store = _store(["мимо " * 100, "один один один " + "слово " * 100])
    ctx = _pack(store, 5, token_count_fn=lambda t: len(t.split()))
    assert ctx.startswith("один")


def test_clip_respects_the_budget_exactly_at_word_granularity():
    store = _store(["раз два три четыре пять шесть семь восемь"])
    for budget in (1, 2, 3, 5, 7):
        ctx = _pack(store, budget, query="раз", token_count_fn=lambda t: len(t.split()))
        assert len(ctx.split()) == budget


def test_clip_gives_up_when_even_one_word_exceeds_the_budget():
    """Honest emptiness: if a single word costs more than the whole budget there is nothing
    truthful to include, and inventing a partial token would be worse."""
    store = _store(["длинноесловище прочее"])
    assert _pack(store, 1, query="длинноесловище", token_count_fn=lambda t: 999) == ""


def test_no_clipping_when_a_chunk_already_fits():
    store = _store(["один два три"])
    ctx = _pack(store, 100, token_count_fn=lambda t: len(t.split()))
    assert ctx == "один два три"          # untouched, no spurious truncation


def test_truncate_helper_is_a_prefix_of_the_input():
    text = "раз два три четыре пять"
    out = rag._truncate_to_budget(text, 3, lambda t: len(t.split()), None)
    assert out == "раз два три" and text.startswith(out)


def test_truncate_helper_handles_empty_and_whitespace():
    assert rag._truncate_to_budget("", 10, None, None) == ""
    assert rag._truncate_to_budget("   ", 10, None, None) == ""


def test_truncate_uses_logarithmically_few_tokenizer_calls():
    """Bisection, not per-word growth: an exact tokenizer is expensive enough that a linear
    scan over a long chunk would show up in TTFT."""
    calls = []

    def counter(text):
        calls.append(text)
        return len(text.split())

    rag._truncate_to_budget("сл " * 1024, 10, counter, None)
    assert len(calls) <= 15               # ~log2(1024) + the initial whole-text check


# --------------------------------------------------------------------- calibration

def test_calibrate_measures_the_real_ratio():
    ratio = rag.calibrate_tokens_per_word(["один два", "три четыре"], lambda t: 6)
    assert ratio == 3.0                     # 12 tokens / 4 words


def test_calibrate_skips_empty_texts():
    assert rag.calibrate_tokens_per_word(["", "один два"], lambda t: 4) == 2.0


def test_calibrate_on_empty_corpus_is_none_not_one():
    """None makes an uncalibrated ratio visibly absent; 1.0 would silently mean 'words'."""
    assert rag.calibrate_tokens_per_word([], lambda t: 5) is None
    assert rag.calibrate_tokens_per_word(["", "  "], lambda t: 5) is None


def test_fallback_ratio_reflects_the_measured_russian_cost():
    assert rag.RU_TOKENS_PER_WORD_FALLBACK > 1.0


# --------------------------------------------------------------------- config resolution

def test_words_unit_disables_both_cost_sources():
    assert resolve_budget_unit(_Cfg("words")) == (None, None)


def test_numeric_unit_is_used_as_a_ratio():
    assert resolve_budget_unit(_Cfg("3.5")) == (None, 3.5)


def test_exact_without_a_model_degrades_to_the_measured_ratio_not_to_words():
    """Losing the tokenizer must cost ACCURACY, not silently change the unit by 3x."""
    fn, ratio = resolve_budget_unit(_Cfg("exact", model_path=None))
    assert fn is None
    assert ratio == rag.RU_TOKENS_PER_WORD_FALLBACK


def test_unreadable_model_also_degrades_to_the_ratio():
    fn, ratio = resolve_budget_unit(_Cfg("exact", model_path="no/such/model.gguf"))
    assert fn is None and ratio == rag.RU_TOKENS_PER_WORD_FALLBACK


@pytest.mark.parametrize("bad", ["tokens", "", "-2", "0"])
def test_bad_unit_raises_instead_of_guessing(bad):
    if bad == "":
        assert resolve_budget_unit(_Cfg(bad)) == (None, rag.RU_TOKENS_PER_WORD_FALLBACK)
        return                                  # empty falls back to the "exact" default
    with pytest.raises(ValueError):
        resolve_budget_unit(_Cfg(bad))
