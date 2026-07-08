"""Hybrid retrieval (BM25 + dense, RRF): dense recovers PARAPHRASE hits that lexical BM25
misses — the biggest remaining quality lever. Uses a deterministic topic embedder so no
model download is needed in tests."""
from ramcrusher.store import Chunk
from ramcrusher.retriever import EmbeddingRetriever
from service.rag import build_index

# deterministic "topic" embedder: paraphrases share a topic even with NO shared word-stems.
_TOPICS = {
    "money":   ["инвестици", "инвестор", "деньг", "финанс", "фонд", "раунд", "капитал",
                "стартап", "привлеч", "венчур"],
    "network": ["нетворкинг", "связ", "знаком", "контакт", "общени", "митап", "встреч"],
    "club":    ["клуб", "сообществ", "резидент", "правил"],
}
def _emb(text):
    t = text.lower()
    return [float(sum(stem in t for stem in stems)) for stems in _TOPICS.values()]


def test_embedding_retriever_uses_separate_query_embed_fn():
    # a query embedder that differs from the passage embedder must be used for the query
    er = EmbeddingRetriever(embed_fn=_emb, query_embed_fn=_emb)
    er.index([Chunk(0, "венчурные инвестиции и раунды", 4, "s", 0),
              Chunk(1, "меню столовой клуба", 3, "s", 1)])
    sc = er.scores("как привлечь деньги в стартап")   # money-topic paraphrase, no shared stems
    assert sc[0] > sc[1]


def test_hybrid_dense_recovers_paraphrase_bm25_misses():
    docs = [
        {"text": "Эксперт по венчурным инвестициям помогает готовить раунды и оценку.",
         "kind": "post", "ref_id": "P9", "domain_id": "D", "title": "инвест"},
        {"text": "Расписание бассейна и столовой клуба на выходные.",
         "kind": "post", "ref_id": "X", "domain_id": "D", "title": "быт"},
    ]
    q = "как привлечь деньги в стартап"        # paraphrase: shares NO stems with the answer

    # BM25-only cannot distinguish (paraphrase -> the answer chunk scores 0)
    bm = build_index(docs, chunk_tokens=40, overlap=4)
    bm_scored = dict((c.ref_id, s) for c, s in bm.retrieve_scored(q, k=2))
    assert bm_scored.get("P9", 0.0) == 0.0

    # hybrid (BM25 + dense) ranks the paraphrase-relevant answer FIRST
    hyb = build_index(docs, chunk_tokens=40, overlap=4, embed_fns=(_emb, _emb))
    top = hyb.retrieve_scored(q, k=1)
    assert top[0][0].ref_id == "P9"
