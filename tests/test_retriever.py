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


def test_hybrid_rrf_robust_to_a_noisy_component():
    from ramcrusher.retriever import Retriever
    chunks = _chunks(["needle 48213 here", "filler a", "filler b", "filler c", "filler d"])

    class Good(Retriever):          # ranks the needle #1
        def index(self, c): self._chunks = list(c)
        def scores(self, q): return [10.0 if "48213" in c.text else 0.0 for c in self._chunks]

    class Noise(Retriever):         # uniform -> pure noise
        def index(self, c): self._chunks = list(c)
        def scores(self, q): return [1.0] * len(self._chunks)

    h = HybridRetriever([(Good(), 0.5), (Noise(), 0.5)])   # default = RRF
    h.index(chunks)
    assert "48213" in h.search("code", k=1)[0].text        # RRF keeps the strong signal


def test_hybrid_adaptive_skips_flat_component_at_scale():
    from ramcrusher.retriever import Retriever
    # 50 chunks: the good retriever ranks the needle #1; the noisy one is uniform.
    chunks = _chunks(["needle 48213"] + [f"filler {i}" for i in range(49)])

    class Good(Retriever):
        def index(self, c): self._chunks = list(c)
        def scores(self, q): return [5.0 if "48213" in c.text else float(i % 3)
                                     for i, c in enumerate(self._chunks)]

    class Flat(Retriever):
        def index(self, c): self._chunks = list(c)
        def scores(self, q): return [1.0] * len(self._chunks)   # zero spread -> no signal

    h = HybridRetriever([(Good(), 0.5), (Flat(), 0.5)], adaptive=True)
    h.index(chunks)
    assert "48213" in h.search("q", k=1)[0].text     # flat component skipped -> good signal wins


def test_scores_align_to_chunk_order():
    r = BM25Retriever()
    r.index(CORPUS)
    s = r.scores("bees dancing flowers")
    assert len(s) == len(CORPUS)
    assert s[3] == max(s)          # the bees chunk scores highest
