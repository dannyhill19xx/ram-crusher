"""RAG glue: retrieve (BM25, Cyrillic-fixed) -> domain filter + fresh boost ->
KnapsackPolicy pack under a SMALL budget (fast TTFT) -> assemble prompt + links.
Reuses ramcrusher components (store/retriever/policy/window); NOT Engine.answer
(which is non-streaming). v1 is BM25-only (dense/embeddings deferred to save RAM).

This module is domain-agnostic by design: it knows nothing about any customer's
`kind` vocabulary, schema, or persona. A customer's own vocabulary (e.g. "event"/
"community" intent boosting) is supplied as `intent_rules` at call time by their
tenant config (service/tenant.py) or their integration adapter (integrations/) --
never hardcoded here. That's the product boundary: this engine is what every
tenant shares; anything domain-specific lives in the caller."""
from ramcrusher.store import ContextStore
from ramcrusher.retriever import BM25Retriever, EmbeddingRetriever, HybridRetriever, make_stemmer
from ramcrusher.policy import Candidate, KnapsackPolicy

_WORDS = lambda s: len(s.split())          # word-count token proxy (llama.cpp enforces n_ctx)
_policy = KnapsackPolicy()


def build_index(docs, chunk_tokens=256, overlap=32, embed_fns=None,
                dense_weight=0.7, sparse_weight=1.0) -> ContextStore:
    """BM25 (Russian-stemmed) index by default. If `embed_fns=(doc_embed, query_embed)` is
    given, build a HYBRID retriever (BM25 + dense) fused with RRF (k0=60) — dense recovers
    paraphrase/synonym hits BM25 misses; BM25 keeps the edge on RU proper nouns/codes (hence
    sparse_weight >= dense_weight). The query-adaptive gate skips a component with no signal."""
    bm25 = BM25Retriever(stemmer=make_stemmer())
    if embed_fns is not None:
        doc_embed, query_embed = embed_fns
        dense = EmbeddingRetriever(embed_fn=doc_embed, query_embed_fn=query_embed)
        retriever = HybridRetriever([(bm25, sparse_weight), (dense, dense_weight)],
                                    fusion="rrf", k0=60, adaptive=True)
    else:
        retriever = bm25
    store = ContextStore(chunk_tokens=chunk_tokens, overlap=overlap, retriever=retriever)
    store.ingest_docs(docs)
    return store


def _fresh_boost(chunk, score):
    # 'fresh' bias: events/posts get a small multiplicative bump so recent/upcoming
    # club content is preferred when the user asks for what's new. Kind is a coarse
    # recency proxy here (real timestamps enter via the ETL doc order at index time).
    return score * (1.15 if chunk.kind in ("event", "post") else 1.0)


def retrieve_and_pack(store: ContextStore, question, domain, fresh, budget_tokens,
                      reranker=None, retrieve_k=20, rerank_top=5, rerank_min_score=None,
                      intent_rules=()):
    """Return (prompt, links). Retrieve WIDE (BM25, retrieve_k), optionally rerank and keep
    only the top `rerank_top` (shrinks the prompt -> cuts prefill/TTFT), then knapsack-pack
    under the token budget. `rerank_min_score` (if set) DROPS reranked chunks below that
    cross-encoder score — weak/irrelevant chunks are removed, and if none survive the context
    is empty so the model abstains ("нет информации"). `domain` = domain_id to keep (empty=all).

    `intent_rules`: an optional sequence of objects with `.pattern` (a compiled `re.Pattern`)
    and `.kind` attributes (service.tenant.IntentRule), tenant-supplied — if the query matches
    a rule's pattern, chunks of that `kind` float above equally/near-relevant chunks of other
    kinds (a query-aware classifier, cheaper than a second model call). Empty by default: a
    tenant with no domain-specific `kind` vocabulary
    just doesn't pass any, and retrieval falls back to pure relevance order."""
    scored = store.retrieve_scored(question, k=retrieve_k)
    domain_set = set(domain or [])
    surviving = []                                   # [(chunk, relevance_score)]
    for chunk, sc in scored:
        if domain_set and chunk.domain_id not in domain_set:
            continue
        if sc <= 0:
            continue
        surviving.append((chunk, sc))

    # Query-intent routing: float the kind the user is asking about above equally/near-relevant
    # chunks of other kinds -- the rules themselves are tenant-supplied, not hardcoded here.
    q = question or ""
    boost_kind = next((rule.kind for rule in intent_rules if rule.pattern.search(q)), None)
    _order = (lambda p: ((p[0].kind == boost_kind) if boost_kind else False, p[1]))

    if reranker is not None and surviving:            # cross-encoder rerank -> threshold -> top few
        ranked = reranker.rank(question, [ch for ch, _ in surviving])
        if rerank_min_score is not None:              # abstain gate uses TRUE relevance, not the boost
            ranked = [(ch, s) for ch, s in ranked if s >= rerank_min_score]
        if boost_kind:                                # intent-kind first among survivors, then by score
            ranked = sorted(ranked, key=_order, reverse=True)
        picked = ranked[:rerank_top]
    else:                                             # no reranker: BM25 order (+ events-first), cap
        surviving.sort(key=_order, reverse=True)
        picked = surviving[:rerank_top]

    # Pack under budget. Use a positive rank-descending score (robust to negative
    # cross-encoder logits); keep the real relevance for the link display.
    cand_chunk, real = [], {}
    n = len(picked)
    for idx, (chunk, rel) in enumerate(picked):
        pack_score = float(n - idx)
        if fresh:
            pack_score = _fresh_boost(chunk, pack_score)
        cand = Candidate(text=chunk.text, tokens=_WORDS(chunk.text), score=pack_score)
        cand_chunk.append((cand, chunk)); real[id(cand)] = rel
    by_id = {id(c): ch for c, ch in cand_chunk}
    sel = _policy.select([c for c, _ in cand_chunk], budget=budget_tokens)
    kept_chunks = [by_id[id(c)] for c in sel.kept]
    # Return only the retrieved CONTEXT block; the caller passes (system, context, question)
    # to the chat template so the model gets proper role turns (no prompt leak / looping).
    # Page-level provenance (P0): when a chunk carries a page, prefix it with a citation tag so the
    # model can attribute claims to "стр. N" of a specific document; unpaged chunks are unchanged.
    def _cite(ch):
        return f"[{ch.title or ch.source}, стр. {ch.page}] " if ch.page is not None else ""
    context = "\n\n".join(_cite(ch) + ch.text for ch in kept_chunks)
    # links: dedup by (kind, ref_id), best relevance first; carry page for a page-level citation
    seen, links = set(), []
    for c in sel.kept:
        ch = by_id[id(c)]
        key = (ch.kind, ch.ref_id)
        if ch.ref_id and key not in seen:
            seen.add(key)
            link = {"kind": ch.kind, "ref_id": ch.ref_id,
                    "title": ch.title or "", "score": round(float(real[id(c)]), 4)}
            if ch.page is not None:
                link["page"] = ch.page
            links.append(link)
    return context, links
