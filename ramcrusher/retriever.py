"""[3b] Retrieval strategies — pluggable behind ContextStore.

All retrievers implement `index(chunks)` and `scores(query) -> list[float]`
(one score per chunk, aligned to chunk order). `search(query, k)` is provided
by the base class. BM25 needs no dependencies; EmbeddingRetriever takes an
injectable `embed_fn` (str -> vector) so dense retrieval works with any
embedding backend (llama.cpp embeddings, sentence-transformers, ...).
"""
import math
import re

_WORD = re.compile(r"[A-Za-z0-9]+")


def _words(text):
    return _WORD.findall(text.lower())


class Retriever:
    def index(self, chunks):
        raise NotImplementedError

    def scores(self, query):
        raise NotImplementedError

    def search(self, query, k=5):
        sc = self.scores(query)
        order = sorted(range(len(self._chunks)), key=lambda i: sc[i], reverse=True)
        return [self._chunks[i] for i in order[:k]]


class BM25Retriever(Retriever):
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self._chunks = []

    def index(self, chunks):
        self._chunks = list(chunks)
        self._tf, self._len, self._df = [], [], {}
        for c in self._chunks:
            terms = _words(c.text)
            tf = {}
            for t in terms:
                tf[t] = tf.get(t, 0) + 1
            self._tf.append(tf)
            self._len.append(len(terms))
            for t in tf:
                self._df[t] = self._df.get(t, 0) + 1
        self._avgdl = (sum(self._len) / len(self._len)) if self._len else 0.0

    def _idf(self, term):
        n = len(self._chunks)
        nt = self._df.get(term, 0)
        return math.log(1 + (n - nt + 0.5) / (nt + 0.5))

    def scores(self, query):
        qs = set(_words(query))
        out = []
        for i in range(len(self._chunks)):
            tf, dl, s = self._tf[i], self._len[i] or 1, 0.0
            for t in qs:
                f = tf.get(t, 0)
                if f:
                    s += self._idf(t) * (f * (self.k1 + 1)) / (
                        f + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1)))
            out.append(s)
        return out


def _norm(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class EmbeddingRetriever(Retriever):
    def __init__(self, embed_fn):
        self.embed_fn = embed_fn
        self._chunks = []

    def index(self, chunks):
        self._chunks = list(chunks)
        self._embs = [_norm(self.embed_fn(c.text)) for c in self._chunks]

    def scores(self, query):
        q = _norm(self.embed_fn(query))
        return [sum(a * b for a, b in zip(q, e)) for e in self._embs]


def _minmax(v):
    lo, hi = min(v), max(v)
    if hi - lo < 1e-12:
        return [0.0] * len(v)
    return [(x - lo) / (hi - lo) for x in v]


class HybridRetriever(Retriever):
    """Fuse component retrievers. Default fusion is **reciprocal-rank fusion (RRF)**:
    each component contributes w/(k0+rank), which is robust to score scale and to a
    component that is pure noise (min-max score-averaging lets a noisy retriever
    dilute a strong one — measured in spike/dense_retrieval.py). fusion="score"
    keeps the legacy min-max weighted-sum."""

    def __init__(self, parts, fusion="rrf", k0=60):
        self.parts = parts            # list of (retriever, weight)
        self.fusion = fusion
        self.k0 = k0
        self._chunks = []

    def index(self, chunks):
        self._chunks = list(chunks)
        for r, _ in self.parts:
            r.index(chunks)

    def scores(self, query):
        n = len(self._chunks)
        combined = [0.0] * n
        for r, w in self.parts:
            s = r.scores(query)
            if self.fusion == "rrf":
                order = sorted(range(n), key=lambda i: s[i], reverse=True)
                for rank, idx in enumerate(order):
                    combined[idx] += w / (self.k0 + rank + 1)
            else:
                for i, v in enumerate(_minmax(s)):
                    combined[i] += w * v
        return combined
