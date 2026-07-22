"""Quality vs a NAIVE generic RAG baseline -- the comparison asked for when
scoping "commercial, competitive with analogs": how much does this project's
RU-specific engineering (contextual chunk anchors from integrations/atlanty/etl.py,
Russian-stemmed BM25, hybrid BM25+dense, event/community intent routing)
actually buy over what an out-of-the-box LangChain/LlamaIndex-style default
retriever would do on the SAME content? Same GOLD query set as
atlanty_retrieval_eval.py, so this is directly comparable to that ablation.

Honest scope: "naive" is built from THIS project's own primitives with every
RU-specific lever switched OFF (no stemmer, no chunk anchors, no community
situating, no hybrid dense, no intent routing) -- not a literal run of
LangChain/LlamaIndex itself (no such dependency here, no network calls). It
isolates exactly what the sovereign tuning contributes over the generic
default those frameworks would give you, rather than testing a specific
library's idiosyncrasies (chunking strategy, default k, etc. vary a lot
between frameworks and versions -- the generic-default SHAPE is what's
comparable, not one library's exact numbers).

Run: PYTHONIOENCODING=utf-8 python -m spike.atlanty_vs_naive_baseline_eval
"""
from ramcrusher.store import ContextStore
from ramcrusher.retriever import BM25Retriever
from integrations.atlanty.etl import build_docs
from service.rag import build_index, retrieve_and_pack
from spike.atlanty_retrieval_eval import CORPUS, GOLD


def _naive_docs(corpus):
    """Same raw fields as service.etl.build_docs pulls from Postgres, but
    WITHOUT the contextual chunk anchor (_KIND_LEAD: "Мероприятие клуба...")
    and WITHOUT situating a chunk with its community name -- plain
    title+description/text concatenation, as a generic ETL would emit."""
    docs = []
    for d in corpus.get("departments", []):
        text = " ".join(filter(None, [d.get("name"), d.get("description"), d.get("constitution")]))
        docs.append({"kind": "community", "ref_id": d["id"], "domain_id": d["id"],
                     "title": d.get("name"), "text": text})
    for e in corpus.get("events", []):
        text = " ".join(filter(None, [e.get("title"), e.get("description")]))
        docs.append({"kind": "event", "ref_id": e["id"], "domain_id": e.get("community_id", ""),
                     "title": e.get("title"), "text": text})
    for p in corpus.get("posts", []):
        text = " ".join(filter(None, [p.get("title"), p.get("text")]))
        docs.append({"kind": "post", "ref_id": p["id"], "domain_id": p.get("community_id", ""),
                     "title": p.get("title"), "text": text})
    return docs


def _naive_store(docs):
    # generic BM25 default: no RU stemmer, no hybrid dense, no reranker
    store = ContextStore(chunk_tokens=120, overlap=16, retriever=BM25Retriever())
    store.ingest_docs(docs)
    return store


def _score_naive(store):
    """Plain top-k retrieval, no domain filter / intent routing / reranking --
    what calling a default .as_retriever() and taking top-3 looks like."""
    hits3 = mrr = 0.0
    for q, gold in GOLD:
        scored = store.retrieve_scored(q, k=5)
        order = [c.ref_id for c, _ in scored]
        top3 = order[:3]
        rank = next((i + 1 for i, r in enumerate(order) if r in gold), 0)
        hits3 += 1 if (gold & set(top3)) else 0
        mrr += (1.0 / rank) if rank else 0.0
    n = len(GOLD)
    return hits3 / n, mrr / n


def _score_sovereign(store):
    """The real service/rag.py pipeline: contextual chunks (baked into `store`
    at index time) + intent routing + domain-aware packing."""
    hits3 = mrr = 0.0
    for q, gold in GOLD:
        _, links = retrieve_and_pack(store, q, domain=[], fresh=False, budget_tokens=400,
                                     retrieve_k=20, rerank_top=5)
        order = [l["ref_id"] for l in links]
        top3 = order[:3]
        rank = next((i + 1 for i, r in enumerate(order) if r in gold), 0)
        hits3 += 1 if (gold & set(top3)) else 0
        mrr += (1.0 / rank) if rank else 0.0
    n = len(GOLD)
    return hits3 / n, mrr / n


def main():
    de = qe = None
    try:
        from service.embed import make_embedder
        de, qe = make_embedder()
    except Exception as ex:
        print(f"  (no embedder, sovereign runs BM25-only-but-tuned: {ex})")

    naive_store = _naive_store(_naive_docs(CORPUS))
    sovereign_docs = build_docs(CORPUS)   # applies _KIND_LEAD + community situating
    sovereign_store = build_index(sovereign_docs, chunk_tokens=120, overlap=16,
                                  embed_fns=((de, qe) if de else None))

    print(f"  {'config':42}{'recall@3':>10}{'MRR':>8}")
    r3_n, mrr_n = _score_naive(naive_store)
    print(f"  {'naive (no stemmer/anchor/hybrid/intent)':42}{r3_n:>10.2f}{mrr_n:>8.2f}")
    r3_s, mrr_s = _score_sovereign(sovereign_store)
    print(f"  {'sovereign (RAM Crusher, current)':42}{r3_s:>10.2f}{mrr_s:>8.2f}")

    print(f"\n  delta: recall@3 {r3_n:+.2f} -> {r3_s:+.2f} ({(r3_s - r3_n):+.2f}), "
          f"MRR {mrr_n:+.2f} -> {mrr_s:+.2f} ({(mrr_s - mrr_n):+.2f})")
    print("\n  READ: this isolates what RU-specific tuning buys over a generic default on the")
    print("  SAME n=10 hard-query set atlanty_retrieval_eval.py uses (paraphrase, topic-in-")
    print("  community, temporal, category queries) -- small n, one corpus, not a claim that")
    print("  generalizes to arbitrary content; expand GOLD before citing this number externally.")


if __name__ == "__main__":
    main()
