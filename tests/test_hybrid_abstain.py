"""Tests for the hybrid retriever's magnitude veto (the ability to say "nothing matched").

Background (measured 2026-07-30, bench/ru_eval.py): RRF scores every chunk by RANK, so the worst
chunk in the corpus still gets w/(k0+n) > 0. The caller's `score <= 0` abstain filter therefore
never fires under hybrid retrieval — measured abstain precision 0.667 (BM25-only) -> 0.000
(hybrid) on 10 unanswerable queries. The veto restores it: rank decides ORDER, magnitude decides
EXISTENCE.
"""
import pytest

from ramcrusher.retriever import BM25Retriever, EmbeddingRetriever, HybridRetriever, make_stemmer
from ramcrusher.store import Chunk


def _chunks(texts):
    return [Chunk(id=i, text=t, tokens=len(t.split()), source="s", position=i)
            for i, t in enumerate(texts)]


class _FixedDense:
    """Dense stand-in returning scripted similarities, so the veto arithmetic is tested without
    downloading an embedder."""

    def __init__(self, sims):
        self.sims = sims

    def index(self, chunks):
        self._n = len(chunks)

    def scores(self, query):
        return list(self.sims)


CHUNKS = _chunks(["договор поставки товара", "встреча резидентов клуба", "отчёт о продажах"])


def _hybrid(dense_sims, min_scores):
    bm = BM25Retriever(stemmer=make_stemmer())
    dense = _FixedDense(dense_sims)
    h = HybridRetriever([(bm, 1.0), (dense, 0.7)], fusion="rrf", k0=60, adaptive=True,
                        min_scores=min_scores)
    h.index(CHUNKS)
    return h


# ---------------------------------------------------------------- the defect being fixed

def test_plain_rrf_gives_every_chunk_a_positive_score():
    """This is WHY the veto is needed: with no floor, a query matching nothing still ranks
    everything, so a caller filtering on `score > 0` can never abstain."""
    h = _hybrid([0.1, 0.1, 0.1], min_scores=None)
    scores = h.scores("совершенно посторонний запрос про футбол")
    assert all(s > 0 for s in scores)


# ---------------------------------------------------------------- the veto itself

def test_veto_zeroes_scores_when_no_component_has_evidence():
    h = _hybrid([0.30, 0.28, 0.25], min_scores=[1e-9, 0.55])
    # no lexical overlap -> BM25 all-zero; dense top-1 0.30 < 0.55 -> no evidence anywhere
    assert h.scores("футбол турнир расписание") == [0.0, 0.0, 0.0]


def test_lexical_evidence_alone_defeats_the_veto():
    """BM25 finding a real term is evidence, regardless of how weak the dense signal is."""
    h = _hybrid([0.10, 0.10, 0.10], min_scores=[1e-9, 0.55])
    scores = h.scores("договор")
    assert max(scores) > 0


def test_dense_evidence_alone_defeats_the_veto():
    """The paraphrase case: no shared words, but a strong semantic match must survive."""
    h = _hybrid([0.80, 0.20, 0.20], min_scores=[1e-9, 0.55])
    scores = h.scores("абсолютно другие слова без пересечений")
    assert max(scores) > 0


def test_floor_is_inclusive_at_the_boundary():
    """A similarity exactly at the floor counts as evidence: the floor is the minimum ACCEPTED
    value, so an off-by-one here would silently reject the calibration point."""
    assert max(_hybrid([0.55, 0.1, 0.1], min_scores=[1e-9, 0.55]).scores("нет слов")) > 0
    assert max(_hybrid([0.549, 0.1, 0.1], min_scores=[1e-9, 0.55]).scores("нет слов")) == 0.0


def test_none_floor_means_that_component_can_never_veto():
    """An ungated component always counts as evidence — otherwise adding a floor to one part
    would silently gate the others too."""
    h = _hybrid([0.01, 0.01, 0.01], min_scores=[None, 0.55])
    assert max(h.scores("футбол турнир")) > 0


def test_no_min_scores_preserves_previous_behaviour():
    h = _hybrid([0.01, 0.01, 0.01], min_scores=None)
    assert max(h.scores("футбол турнир")) > 0


def test_misaligned_min_scores_is_rejected_loudly():
    """A floor list that does not line up with the parts would silently gate the wrong
    component — the worst kind of bug in a safety filter."""
    with pytest.raises(ValueError):
        HybridRetriever([(BM25Retriever(), 1.0), (_FixedDense([0.5]), 0.7)],
                        min_scores=[0.5])


def test_veto_survives_an_empty_index():
    bm = BM25Retriever(stemmer=make_stemmer())
    h = HybridRetriever([(bm, 1.0), (_FixedDense([]), 0.7)], min_scores=[1e-9, 0.55])
    h.index([])
    assert h.scores("что угодно") == []


# ---------------------------------------------------------------- wiring through the service

def test_build_index_threads_the_floor_into_the_retriever():
    from service.rag import build_index
    docs = [{"text": "договор поставки товара", "kind": "note", "ref_id": "r0", "title": "t"}]
    embed = (lambda t: [1.0, 0.0], lambda t: [1.0, 0.0])
    store = build_index(docs, embed_fns=embed, dense_abstain_floor=0.55)
    assert store.retriever.min_scores == [1e-9, 0.55]

    store_off = build_index(docs, embed_fns=embed)
    assert store_off.retriever.min_scores is None       # default stays never-abstain


def test_abstain_floor_defaults_to_off_in_config():
    """The trade is real (measured: -10% recall on real club data for +0.70 abstain precision on
    the synthetic set), so it must be an explicit operator choice, not a silent default."""
    from service.config import RagConfig
    assert RagConfig().dense_abstain_floor is None
