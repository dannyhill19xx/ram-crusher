"""Cross-encoder reranking seam (spec speedup NOW-2). Retrieve wide (BM25), then rerank
(query,chunk) pairs and keep only the top few — this cuts the retrieved-doc share of the
prompt ~linearly, which is the dominant, otherwise-uncacheable TTFT cost on CPU.

`Reranker` wraps any score_fn(query, [texts]) -> [float] so it is testable with a fake.
`make_reranker` builds a real CPU reranker (FlashRank ONNX INT8 by default — the scout's
CPU-fast pick; multilingual incl. Russian) lazily. Injectable for tests/alt backends."""


class Reranker:
    def __init__(self, score_fn):
        self._fn = score_fn

    def rank(self, query, chunks):
        """Return [(chunk, score)] sorted best-first."""
        if not chunks:
            return []
        scores = self._fn(query, [c.text for c in chunks])
        pairs = list(zip(chunks, (float(s) for s in scores)))
        pairs.sort(key=lambda p: p[1], reverse=True)
        return pairs

    def top(self, query, chunks, n):
        return [c for c, _ in self.rank(query, chunks)[:n]]


def make_reranker(injected=None, model_name="ms-marco-MultiBERT-L-12"):
    """Return a Reranker. `injected` = a score_fn (tests / custom). Otherwise build a
    FlashRank CPU reranker lazily. Default is the MULTILINGUAL model (ms-marco-MultiBERT-L-12,
    100+ langs, Apache-2.0, torch-free) — NOT the English-only MiniLM, which mis-scores
    Russian query/chunk pairs (out-of-domain). For higher RU quality consider a torch/ONNX
    'bge-reranker-v2-m3'. Validate on a Russian golden set."""
    if injected is not None:
        return Reranker(injected)
    from flashrank import Ranker, RerankRequest
    ranker = Ranker(model_name=model_name)

    def score(query, texts):
        req = RerankRequest(query=query,
                            passages=[{"id": i, "text": t} for i, t in enumerate(texts)])
        out = [0.0] * len(texts)
        for r in ranker.rerank(req):
            out[int(r["id"])] = float(r["score"])
        return out
    return Reranker(score)
