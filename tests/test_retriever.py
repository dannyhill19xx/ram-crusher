from ramcrusher.store import Chunk
from ramcrusher.retriever import BM25Retriever, EmbeddingRetriever, HybridRetriever


def _chunks(texts):
    return [Chunk(id=i, text=t, tokens=len(t.split()), source="c", position=i)
            for i, t in enumerate(texts)]


CORPUS = _chunks([
    "the harbor exported salt and dried fish to northern provinces",
    "the access code for project meridian is 48213",
    "mountain weather changes quickly so hikers carry clothing",
    "bees communicate the direction of flowers by dancing",
])


def test_bm25_retriever_ranks_needle_first():
    r = BM25Retriever()
    r.index(CORPUS)
    hits = r.search("access code for project meridian", k=2)
    assert len(hits) == 2
    assert "48213" in hits[0].text


def test_embedding_retriever_ranks_needle_first():
    # deterministic bag-of-concept embedder over salient terms
    vocab = ["access", "code", "project", "meridian", "harbor", "weather", "bees"]
    def embed(text):
        w = text.lower().split()
        return [float(w.count(v)) for v in vocab]
    r = EmbeddingRetriever(embed)
    r.index(CORPUS)
    hits = r.search("access code for project meridian", k=2)
    assert "48213" in hits[0].text


def test_hybrid_combines_and_finds_needle():
    vocab = ["access", "code", "project", "meridian"]
    embed = lambda t: [float(t.lower().split().count(v)) for v in vocab]
    r = HybridRetriever([(BM25Retriever(), 0.5), (EmbeddingRetriever(embed), 0.5)])
    r.index(CORPUS)
    hits = r.search("access code project meridian", k=1)
    assert "48213" in hits[0].text


def test_scores_align_to_chunk_order():
    r = BM25Retriever()
    r.index(CORPUS)
    s = r.scores("bees dancing flowers")
    assert len(s) == len(CORPUS)
    assert s[3] == max(s)          # the bees chunk scores highest
