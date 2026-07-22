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
    'bge-reranker-v2-m3'. Validate on a Russian golden set.

    IMPORTANT (found 2026-07-22, spike/sberquad_retrieval_eval.py): scoring passages in ONE
    batched RerankRequest is NOT reliable with this model/onnxruntime combination -- verified
    directly that identical texts get wildly different scores purely from their position in the
    batch (e.g. 6 copies of the same passage scored together: [0.998, 0.033, 0.998, ...]). Scoring
    ONE PASSAGE PER CALL avoids it (verified consistent: ~0.997-0.998 across 6 identical-text
    calls) at the cost of losing ONNX's intra-batch parallelism -- correctness over throughput,
    since a corrupted score is wrong regardless of whether it's the dominant effect. NOTE: this fix
    alone does NOT rescue this model's Russian quality -- re-measured on SberQuAD after the fix,
    recall@3 was still 0.248 vs BM25-only's 0.990 (barely different from the pre-fix 0.276), so the
    "FlashRank hurts Russian" finding (recall@3 1.00->0.67 on the original 10-query set; 0.99->0.25
    on SberQuAD, n=500) is real and NOT an artifact of the batching bug -- this model is genuinely
    poor at judging RU relevance, not just measured incorrectly. RAG_RERANK stays off by default."""
    if injected is not None:
        return Reranker(injected)
    from flashrank import Ranker, RerankRequest
    ranker = Ranker(model_name=model_name)

    def score(query, texts):
        out = []
        for t in texts:
            req = RerankRequest(query=query, passages=[{"id": 0, "text": t}])
            out.append(float(ranker.rerank(req)[0]["score"]))
        return out
    return Reranker(score)
