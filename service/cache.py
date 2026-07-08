"""Semantic answer cache (spec speedup NOW-6): embed the query, cosine-match against stored
(query -> answer+links) pairs, and on a hit return the cached answer — skipping retrieval,
prefill AND decode entirely. Business-club traffic is repetitive, so hits bypass the whole
~25-57s CPU path. The embedder is injectable (tests use a fake); `make_cache` builds a real
lazy CPU embedder. Honest risk: a false hit returns a wrong answer to a similar-but-different
question — tune `threshold` conservatively and seed with curated FAQ."""
import math


def _norm(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class SemanticCache:
    def __init__(self, embed_fn, threshold=0.93, max_entries=512):
        self.embed_fn = embed_fn        # str -> vector (list[float])
        self.threshold = threshold
        self.max_entries = max_entries
        self._entries = []              # [(scope, unit_vec, query, answer, links)]

    def get(self, query, scope=""):
        """Return (answer, links) on a cosine hit >= threshold WITHIN the same scope, else None.
        `scope` partitions the cache by RAG filter (e.g. sorted domain[]) so a D1-scoped answer
        is never served to a D2 query with the same text — a documented false-hit bug pattern."""
        if not self._entries:
            return None
        q = _norm(self.embed_fn(query))
        best, bi = -1.0, -1
        for i, (sc, v, _, _, _) in enumerate(self._entries):
            if sc != scope:
                continue
            s = sum(a * b for a, b in zip(q, v))
            if s > best:
                best, bi = s, i
        if bi >= 0 and best >= self.threshold:
            entry = self._entries.pop(bi)
            self._entries.append(entry)     # LRU: move the hit to the most-recently-used end
            return entry[3], entry[4]
        return None

    def put(self, query, answer, links, scope=""):
        self._entries.append((scope, _norm(self.embed_fn(query)), query, answer, links))
        if len(self._entries) > self.max_entries:
            self._entries.pop(0)        # evict least-recently-used (front)


def make_cache(injected=None, threshold=0.93, model_name="intfloat/multilingual-e5-small"):
    """Return a SemanticCache. `injected` = an embed_fn (tests/custom). Otherwise build a
    lazy CPU embedder (fastembed ONNX by default — small, multilingual incl. Russian)."""
    if injected is not None:
        return SemanticCache(injected, threshold=threshold)
    from fastembed import TextEmbedding
    _model = TextEmbedding(model_name=model_name)

    def embed(text):
        return list(next(_model.embed([text])))
    return SemanticCache(embed, threshold=threshold)
