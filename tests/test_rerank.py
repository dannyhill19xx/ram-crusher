from ramcrusher.store import Chunk
from service.rerank import Reranker, make_reranker


def _chunks():
    return [
        Chunk(id=0, text="расписание бассейна на выходные", tokens=4, source="s", position=0, ref_id="A"),
        Chunk(id=1, text="эксперт по венчурным инвестициям и раундам", tokens=6, source="s", position=1, ref_id="B"),
        Chunk(id=2, text="меню столовой клуба", tokens=3, source="s", position=2, ref_id="C"),
    ]


def test_reranker_reorders_by_score_and_caps_top_n():
    # fake cross-encoder: score = keyword overlap with "инвестиции"
    def score(query, texts):
        return [1.0 if "инвест" in t else 0.0 for t in texts]
    rr = Reranker(score)
    top = rr.top("кто помогает с инвестициями", _chunks(), n=1)
    assert len(top) == 1 and top[0].ref_id == "B"   # the investment chunk floats to #1


def test_reranker_empty_and_passthrough():
    rr = Reranker(lambda q, texts: [0.0] * len(texts))
    assert rr.top("q", [], n=3) == []
    ch = _chunks()
    assert len(rr.top("q", ch, n=10)) == 3          # n larger than available -> all


def test_make_reranker_uses_injected():
    rr = make_reranker(injected=lambda q, texts: list(range(len(texts))))
    ch = _chunks()
    top = rr.top("q", ch, n=1)
    assert top[0].ref_id == "C"                     # injected gives last chunk the highest score
