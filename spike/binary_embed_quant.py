"""Binary/asymmetric embedding quantization for the dense retriever.

Backlog #5 from docs/DAILY-OPTIMIZATION-LOOP.md. Mixedbread reported 32x smaller document
vectors and ~3.8x faster scoring at -0.6 % NDCG on English MTEB by pairing float queries with
1-bit-per-dim documents. This spike measures whether the same tradeoff holds on THIS project's
Russian retrieval, on both the hard synthetic eval (bench/ru_eval.py, 70 docs) and the club
regression gate (spike/atlanty_retrieval_eval.py, 8 docs). Isolates ONE variable: the storage
and scoring of DOCUMENT embeddings. BM25, chunking, reranker, prompt, everything else is held
fixed and inherited from service/rag.py, so any delta is attributable to the quantization.

Scoring math for asymmetric quantization:
    d_bits[i] = 1 if emb[i] >= 0 else 0                (1 bit per dim, packbits -> uint8)
    dot(q, sign(d)) = 2 * (q . d_bits) - q.sum()       (sign in {-1, +1}; expand sign = 2b - 1)
That formula is monotone-related to cosine-with-sign-quantized-d but its magnitude scales with
|q|, so any absolute score floor (like `RAG_DENSE_ABSTAIN_FLOOR`) has to be re-tuned before this
becomes a default -- flagged in the log, not silently re-used.

Symmetric variant: q and d both binarized, score = dim - 2 * popcount(q_bits ^ d_bits). Fastest
in principle (XOR + popcount vectorises hard), but quality drops more; measured here for
completeness so the trade is a table, not an opinion.

Run:
    PYTHONIOENCODING=utf-8 python -m spike.binary_embed_quant
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from bench.ru_eval import build_corpus, build_queries, score
from ramcrusher.retriever import BM25Retriever, HybridRetriever, make_stemmer
from ramcrusher.store import ContextStore


# --------------------------------------------------------------------------- retrievers

class DenseFP32(BM25Retriever.__bases__[0]):  # Retriever base
    """Reference float32 dense retriever using cosine similarity. Same shape as
    ramcrusher.retriever.EmbeddingRetriever; re-implemented here as numpy so all three
    variants (fp32, asymmetric-binary, symmetric-binary) share one scoring loop and the
    quantization is the only moving part."""

    def __init__(self, doc_embed_fn, query_embed_fn):
        self.doc_embed_fn = doc_embed_fn
        self.query_embed_fn = query_embed_fn
        self._chunks = []
        self._D = None  # shape (N, dim), L2-normalized rows

    def index(self, chunks):
        self._chunks = list(chunks)
        rows = [np.asarray(self.doc_embed_fn(c.text), dtype=np.float32) for c in self._chunks]
        M = np.vstack(rows) if rows else np.zeros((0, 1), dtype=np.float32)
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self._D = M / norms

    def scores(self, query):
        q = np.asarray(self.query_embed_fn(query), dtype=np.float32)
        n = np.linalg.norm(q) or 1.0
        q = q / n
        return (self._D @ q).tolist()

    def storage_bytes(self):
        return int(self._D.nbytes) if self._D is not None else 0


class DenseAsymBinary(BM25Retriever.__bases__[0]):
    """Documents stored as 1-bit-per-dim (packed uint8). Query stays float32.
    Score = 2 * (q . unpacked_d) - q.sum(); proportional to q . sign(d). The unpacking is
    done ONCE per index and reused across queries (48B/doc packed on disk, 4*dim B/doc after
    unpack -- so the RAM win at query time is only realised if `keep_packed=True` and we do the
    dot-product against the bit matrix without materialising the +/-1 float form).

    Two paths are provided so the RAM/latency tradeoff is measurable:
      * `keep_packed=False` (default here): materialise a float32 {-1, +1} matrix once at index
        time. Fast scoring, big RAM (same as fp32).
      * `keep_packed=True`: store only the uint8 packed bytes; per-query, unpack and score.
        Small RAM at rest, more work per query. Measured, not chosen a priori.
    """

    def __init__(self, doc_embed_fn, query_embed_fn, keep_packed=False):
        self.doc_embed_fn = doc_embed_fn
        self.query_embed_fn = query_embed_fn
        self.keep_packed = keep_packed
        self._chunks = []
        self._packed = None       # shape (N, dim/8), uint8
        self._signed = None       # shape (N, dim), float32 in {-1, +1}  (if not keep_packed)
        self._dim = 0

    def index(self, chunks):
        self._chunks = list(chunks)
        rows = [np.asarray(self.doc_embed_fn(c.text), dtype=np.float32) for c in self._chunks]
        M = np.vstack(rows) if rows else np.zeros((0, 1), dtype=np.float32)
        self._dim = M.shape[1]
        bits = (M >= 0).astype(np.uint8)  # (N, dim)
        self._packed = np.packbits(bits, axis=1)  # (N, dim/8)
        if not self.keep_packed:
            # cast BEFORE the arithmetic: uint8(2*0 - 1) wraps to 255 rather than -1, which is
            # exactly the trap the first run hit -- recall@3 fell to 0.000 because half the
            # sign matrix was silently 255, not -1. Do the subtract in float.
            self._signed = 2.0 * bits.astype(np.float32) - 1.0  # {-1, +1}

    def scores(self, query):
        q = np.asarray(self.query_embed_fn(query), dtype=np.float32)
        # L2-normalise the query so scores stay comparable across queries. Doc side is bipolar,
        # not unit-norm; that's the point.
        n = np.linalg.norm(q) or 1.0
        q = q / n
        if self._signed is not None:
            return (self._signed @ q).tolist()
        # keep_packed=True: unpack per query, drop the padding bits back to the true dim.
        unpacked = np.unpackbits(self._packed, axis=1)[:, :self._dim].astype(np.float32)
        signed = 2 * unpacked - 1
        return (signed @ q).tolist()

    def storage_bytes(self):
        # The disk/at-rest footprint is what matters for backlog #5; a fp32 materialisation
        # created lazily for speed does not change the RAM story if it can be dropped.
        return int(self._packed.nbytes) if self._packed is not None else 0


class DenseSymBinary(BM25Retriever.__bases__[0]):
    """Both q and d are 1-bit-per-dim. Score = dim - 2 * popcount(q_bits ^ d_bits).
    Present for the full table; the useful production configuration is asymmetric because a
    float query has zero index-time cost and dominates the quality delta."""

    def __init__(self, doc_embed_fn, query_embed_fn):
        self.doc_embed_fn = doc_embed_fn
        self.query_embed_fn = query_embed_fn
        self._chunks = []
        self._packed = None
        self._dim = 0

    def index(self, chunks):
        self._chunks = list(chunks)
        rows = [np.asarray(self.doc_embed_fn(c.text), dtype=np.float32) for c in self._chunks]
        M = np.vstack(rows) if rows else np.zeros((0, 1), dtype=np.float32)
        self._dim = M.shape[1]
        self._packed = np.packbits((M >= 0).astype(np.uint8), axis=1)

    def scores(self, query):
        q = np.asarray(self.query_embed_fn(query), dtype=np.float32)
        qbits = np.packbits((q >= 0).astype(np.uint8))
        xored = np.bitwise_xor(self._packed, qbits[None, :])
        # np.unpackbits then sum is a straight-through way to get popcount per row on any numpy;
        # a bit slower than a lookup table but has no dependency on cpu-popcount.
        pop = np.unpackbits(xored, axis=1).sum(axis=1)
        return (self._dim - 2 * pop).tolist()

    def storage_bytes(self):
        return int(self._packed.nbytes) if self._packed is not None else 0


# --------------------------------------------------------------------------- helpers

def _flat_chunks(store: ContextStore):
    """Return the ordered chunks the store retrievers were indexed with. The store stores
    them internally as ._chunks."""
    return list(store.chunks)


def _build_dense_only(chunks, retriever):
    retriever.index(chunks)
    return retriever


def _rank(dense, queries):
    """Dense-only ranking: sort chunks by score(q). Chunks carry the doc ref_id in .ref_id."""
    out = []
    for q, _gold, _klass in queries:
        s = dense.scores(q)
        order = sorted(range(len(s)), key=lambda i: s[i], reverse=True)
        out.append([dense._chunks[i].ref_id for i in order])
    return out


def _rank_hybrid(chunks, bm25, dense, queries, min_scores=None):
    """BM25 + dense fused via RRF, using the SAME HybridRetriever the production stack uses,
    so the fusion path is not a spike-only implementation. Returns ordered ref_ids per query."""
    hybrid = HybridRetriever([(bm25, 1.0), (dense, 0.7)], fusion="rrf", k0=60,
                             adaptive=True, min_scores=min_scores)
    hybrid._chunks = list(chunks)                # both parts are already indexed
    out = []
    for q, _gold, _klass in queries:
        s = hybrid.scores(q)
        # RRF at rank 0 is always positive, so a rank of "no result" is not derivable from
        # score>0 alone. Use score>0 to keep ordering; empty when veto fires (all zeros).
        if all(v == 0.0 for v in s):
            out.append([])
            continue
        order = sorted(range(len(s)), key=lambda i: s[i], reverse=True)
        out.append([chunks[i].ref_id for i in order])
    return out


def _timed(fn, warmup=1, repeats=7):
    """Median wall time of `fn` in ms. Warm-up run drops the JIT/allocation spike."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(1000.0 * (time.perf_counter() - t0))
    return sorted(ts)[len(ts) // 2]


def _time_scoring(dense, queries, repeats=3):
    """Median wall time per query across `repeats` passes of the full query set. Best-of-3
    would be optimistic here (interference makes CPU look slower, not faster, so the fastest
    run is the truth); median is close enough at this small scale and less sensitive to a
    single warm-cache spike."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for q, _g, _k in queries:
            dense.scores(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return sorted(times)[len(times) // 2]


# --------------------------------------------------------------------------- experiment

def run():
    from integrations.atlanty.etl import build_docs
    from service.embed import make_embedder
    from service.rag import build_index
    from spike.atlanty_retrieval_eval import CORPUS, GOLD as CLUB_GOLD

    print("== loading embedder ==")
    de, qe = make_embedder()

    # --- Hard RU synthetic corpus (70 docs, 29 queries incl. 10 abstain) ---
    print("\n== hard RU eval (70 docs, 29 queries) ==")
    docs_hard = build_corpus(n_per_kind=10)
    queries_hard = build_queries(n_per_kind=10)

    # Build a store to inherit the exact chunker/store shape production uses, then take its
    # chunk list and re-index each dense variant against it. This keeps everything except the
    # dense storage identical across variants.
    store_hard = build_index(docs_hard, chunk_tokens=256, overlap=32)  # bm25-only shell
    chunks_hard = _flat_chunks(store_hard)

    variants = [
        ("fp32 (baseline)", DenseFP32(de, qe)),
        ("asym-binary (fp32 q * 1-bit d)", DenseAsymBinary(de, qe, keep_packed=False)),
        ("asym-binary, packed-only", DenseAsymBinary(de, qe, keep_packed=True)),
        ("sym-binary (1-bit q * 1-bit d)", DenseSymBinary(de, qe)),
    ]

    for name, dense in variants:
        t0 = time.perf_counter()
        _build_dense_only(chunks_hard, dense)
        idx_s = time.perf_counter() - t0
        ranked = _rank(dense, queries_hard)
        m = score(ranked, queries_hard, k=3)
        scoring_ms = 1000.0 * _time_scoring(dense, queries_hard)
        bytes_per_doc = dense.storage_bytes() / max(1, len(chunks_hard))
        print(f"\n-- {name} --")
        print(f"  index_s={idx_s:.3f}  scoring_ms/query={scoring_ms:.3f}  bytes/doc={bytes_per_doc:.1f}")
        print(f"  recall@3={m['recall_at_3']:.3f}  MRR={m['mrr']:.3f}  "
              f"abstain_precision={m['abstain_precision']:.3f}")
        print(f"  per_class={ {k: round(v, 3) for k, v in m['per_class'].items()} }")

    # --- Hybrid: BM25 + each dense variant (the actual production shape) ---
    print("\n== hard RU eval, HYBRID (BM25 + dense variant) ==")
    bm25 = BM25Retriever(stemmer=make_stemmer())
    bm25.index(chunks_hard)
    for name, dense in variants:
        dense.index(chunks_hard)  # rebuild (harmless; index is deterministic)
        ranked = _rank_hybrid(chunks_hard, bm25, dense, queries_hard)
        m = score(ranked, queries_hard, k=3)
        print(f"  {name:38} recall@3={m['recall_at_3']:.3f}  MRR={m['mrr']:.3f}  "
              f"abstain={m['abstain_precision']:.3f}  paraphrase={m['per_class'].get('paraphrase', 0.0):.2f}")

    # --- Scale microbench: the RAM/latency win is a function of N ---
    # At 70 docs the wall time reported above is dominated by the fastembed query-encode call
    # (~10 ms), not the dot product. So the "scoring_ms/query" column above measures the WRONG
    # thing. Here we call each variant's scores() function on a synthetic 5000-doc index with a
    # pre-embedded query, so only the dot-product / popcount is measured.
    print("\n== scoring microbench, N=5000, dim=384, query pre-embedded ==")
    rng = np.random.default_rng(20260731)
    fake_docs = rng.standard_normal((5000, 384)).astype(np.float32)
    fake_query = rng.standard_normal(384).astype(np.float32)

    # helper to swap in the fake vectors bypassing the fastembed model
    def _bench(kind):
        if kind == "fp32":
            norms = np.linalg.norm(fake_docs, axis=1, keepdims=True); norms[norms == 0] = 1
            D = fake_docs / norms
            q = fake_query / (np.linalg.norm(fake_query) or 1)
            t = _timed(lambda: D @ q)
            return int(D.nbytes), t
        if kind == "asym":
            packed = np.packbits((fake_docs >= 0).astype(np.uint8), axis=1)
            q = fake_query / (np.linalg.norm(fake_query) or 1)
            def scoring():
                unpacked = np.unpackbits(packed, axis=1).astype(np.float32)
                signed = 2 * unpacked - 1
                return signed @ q
            t = _timed(scoring)
            return int(packed.nbytes), t
        if kind == "sym":
            packed = np.packbits((fake_docs >= 0).astype(np.uint8), axis=1)
            qb = np.packbits((fake_query >= 0).astype(np.uint8))
            def scoring():
                x = np.bitwise_xor(packed, qb[None, :])
                return 384 - 2 * np.unpackbits(x, axis=1).sum(axis=1)
            t = _timed(scoring)
            return int(packed.nbytes), t

    for kind in ("fp32", "asym", "sym"):
        nbytes, t_ms = _bench(kind)
        print(f"  {kind:8} bytes={nbytes:>10}  scoring_ms={t_ms:.3f}")

    # --- Club regression gate (real fixture) ---
    # The gate metric is recall@3 / MRR on the 10-query club set through the FULL
    # retrieve_and_pack pipeline. We short-circuit that here to a dense-only + hybrid rank
    # so the ONLY moving part is the dense variant.
    print("\n== club regression gate (8 docs, 10 queries) ==")
    docs_club = build_docs(CORPUS)
    store_club = build_index(docs_club, chunk_tokens=120, overlap=16)
    chunks_club = _flat_chunks(store_club)
    bm25_c = BM25Retriever(stemmer=make_stemmer())
    bm25_c.index(chunks_club)
    queries_club = [(q, gold, "club") for q, gold in CLUB_GOLD]
    for name, dense in variants:
        dense.index(chunks_club)
        ranked = _rank_hybrid(chunks_club, bm25_c, dense, queries_club)
        m = score(ranked, queries_club, k=3)
        print(f"  {name:38} recall@3={m['recall_at_3']:.3f}  MRR={m['mrr']:.3f}")


if __name__ == "__main__":
    run()
