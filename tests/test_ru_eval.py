"""Tests for the RU evaluation instrument itself.

These matter more than they look. On 2026-07-30 this instrument produced three different answers
to the same question (grounding rate 0.750, then 0.562, then 0.406) because of two bugs in the
MEASUREMENT, not the system under test. Only the third number was trustworthy. An instrument that
can be silently wrong is worse than no instrument, so its invariants are pinned here.
"""
import pytest

from bench import ru_eval


# ------------------------------------------------------------------ marker matching

def test_marker_must_match_at_word_boundaries():
    """The bug that inflated two rounds of numbers: "3 банковских дней" is a substring of
    "13 банковских дней", so a clause from the WRONG contract scored as correctly grounded."""
    assert ru_eval.marker_found("3 банковских дней", "3 банковских дней") is True
    assert ru_eval.marker_found("3 банковских дней", "13 банковских дней") is False


def test_marker_not_confused_by_a_longer_decimal():
    assert ru_eval.marker_found("0.10 процента", "0.15 процента") is False
    assert ru_eval.marker_found("0.10 процента", "составляет 0.10 процента за") is True


def test_marker_matches_inside_a_sentence_with_punctuation():
    assert ru_eval.marker_found("города Москвы", "в арбитражном суде города Москвы.") is True


def test_marker_not_confused_by_a_longer_leading_number():
    assert ru_eval.marker_found("в течение 21 лет", "в течение 121 лет") is False


def test_empty_marker_never_matches():
    assert ru_eval.marker_found("", "любой текст") is False
    assert ru_eval.marker_found(None, "любой текст") is False


# ------------------------------------------------------------------ corpus/query consistency

def test_long_corpus_markers_are_unambiguous():
    """The guard that caught the marker bug. If this fails, grounding is unmeasurable: a value
    present in two contracts lets a wrong-document retrieval score as a success."""
    docs, facts = ru_eval.build_long_corpus(12)
    queries = ru_eval.build_long_queries(facts)
    assert ru_eval.assert_markers_unambiguous(docs, queries) is True


def test_assert_markers_rejects_an_ambiguous_marker():
    docs = [{"ref_id": "A", "text": "неустойка 5 процента"},
            {"ref_id": "B", "text": "неустойка 5 процента"}]
    queries = [("q", {"A"}, "неустойка", "5 процента")]
    with pytest.raises(AssertionError, match="ambiguous answer markers"):
        ru_eval.assert_markers_unambiguous(docs, queries)


def test_assert_markers_rejects_a_marker_present_nowhere():
    docs = [{"ref_id": "A", "text": "никаких значений"}]
    queries = [("q", {"A"}, "неустойка", "5 процента")]
    with pytest.raises(AssertionError):
        ru_eval.assert_markers_unambiguous(docs, queries)


def test_long_corpus_refuses_to_exceed_its_unique_court_names():
    """Reusing a court name would silently reintroduce ambiguous markers."""
    with pytest.raises(ValueError, match="unique"):
        ru_eval.build_long_corpus(99)


def test_long_documents_are_long_enough_to_split():
    """The short corpus could not measure chunking at all (22-37 words -> one chunk at every
    size, verified before running a meaningless sweep). The long one must actually split."""
    docs, _facts = ru_eval.build_long_corpus(4)
    assert all(len(d["text"].split()) > 250 for d in docs)


def test_short_corpus_has_answerable_and_unanswerable_queries():
    queries = ru_eval.build_queries(30)
    answerable = [q for q in queries if q[1]]
    abstain = [q for q in queries if not q[1]]
    assert len(answerable) >= 15
    assert len(abstain) >= 8, "too few unanswerable queries to measure abstain precision"


def test_corpus_generation_is_deterministic():
    """Same inputs, same corpus -- otherwise a number measured today is not comparable to the
    same number measured next month."""
    a = ru_eval.build_corpus(10)
    b = ru_eval.build_corpus(10)
    assert [d["ref_id"] for d in a] == [d["ref_id"] for d in b]
    assert [d["text"] for d in a] == [d["text"] for d in b]


# ------------------------------------------------------------------ scoring

def test_score_separates_answerable_from_abstain_axes():
    queries = [("q1", {"A"}, "lexical"), ("q2", set(), "abstain")]
    perfect = ru_eval.score([["A"], []], queries)
    assert perfect["recall_at_3"] == 1.0
    assert perfect["abstain_precision"] == 1.0

    always_answers = ru_eval.score([["A"], ["B"]], queries)
    assert always_answers["recall_at_3"] == 1.0          # recall is unaffected...
    assert always_answers["abstain_precision"] == 0.0    # ...but precision pays for it


def test_score_grounding_reports_the_gap_between_doc_and_clause():
    """The whole point of grounding_rate: retrieving the right DOCUMENT while the answering
    clause never reaches the prompt looks like success to a document-level metric."""
    queries = [("q", {"A"}, "неустойка", "0.05 процента")]
    s = ru_eval.score_grounding(["текст без нужного значения"], queries,
                                ranked_per_query=[["A"]])
    assert s["doc_hit_rate"] == 1.0        # right document...
    assert s["grounding_rate"] == 0.0      # ...useless context


def test_score_grounding_counts_tokens_and_efficiency():
    queries = [("q", {"A"}, "неустойка", "0.05 процента")]
    s = ru_eval.score_grounding(["ставка 0.05 процента итого"], queries,
                                ranked_per_query=[["A"]], token_count_fn=lambda t: 10)
    assert s["grounding_rate"] == 1.0
    assert s["context_tokens"] == 10
    assert s["tokens_per_hit"] == 10


def test_tokens_per_hit_is_infinite_when_nothing_is_grounded():
    """Not a crash and not zero: spending tokens and grounding nothing is infinitely
    inefficient, and a 0 would sort as the best result."""
    queries = [("q", {"A"}, "неустойка", "0.05 процента")]
    s = ru_eval.score_grounding(["пусто"], queries, token_count_fn=lambda t: 5)
    assert s["tokens_per_hit"] == float("inf")
