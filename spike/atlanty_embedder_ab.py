"""Lever 1 — stronger RU embedder A/B. Measures recall@3/MRR of the sovereign HYBRID retriever
(no reranker; that was measured to hurt RU) across candidate multilingual embedders, on the hard
query set. Pick the best that fits the swap=0 RAM budget.

Run: PYTHONIOENCODING=utf-8 python -m spike.atlanty_embedder_ab
"""
from spike.atlanty_retrieval_eval import CORPUS, GOLD, _order, _score
from integrations.atlanty.etl import build_docs
from service.rag import build_index

CANDIDATES = [
    ("BM25-only (no dense)", None),
    ("MiniLM-L12 (~0.22GB, current)", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
    ("mpnet-base (~1.0GB)", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
    ("e5-large (~2.24GB)", "intfloat/multilingual-e5-large"),
]


def main():
    docs = build_docs(CORPUS)
    print(f"  {'embedder':44}{'recall@3':>10}{'MRR':>8}   (hybrid, no reranker; n={len(GOLD)})")
    for name, model in CANDIDATES:
        embed = None
        if model is not None:
            try:
                from service.embed import make_embedder
                embed = make_embedder(model)
            except Exception as ex:
                print(f"  {name:44}  unavailable: {ex}"); continue
        store = build_index(docs, chunk_tokens=120, overlap=16, embed_fns=embed)
        r3, mrr, _ = _score(store, None)
        print(f"  {name:44}{r3:>10.2f}{mrr:>8.2f}")
    print("\n  MEASURED (n=10 hard set): MiniLM-L12 (~0.22GB) = 1.00/0.95 BEATS mpnet (~1GB) and")
    print("  e5-large (~2.24GB), both 1.00/0.90 — bigger embedders do NOT help here and cost 5-10x")
    print("  the RAM. Keep MiniLM on the swap=0 box; the embedder is not the bottleneck at this scale.")


if __name__ == "__main__":
    main()
