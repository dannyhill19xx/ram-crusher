"""RAG glue: retrieve (BM25, Cyrillic-fixed) -> domain filter + fresh boost ->
KnapsackPolicy pack under a SMALL budget (fast TTFT) -> assemble prompt + links.
Reuses ramcrusher components (store/retriever/policy/window); NOT Engine.answer
(which is non-streaming). v1 is BM25-only (dense/embeddings deferred to save RAM)."""
import re

from ramcrusher.store import ContextStore
from ramcrusher.retriever import BM25Retriever, EmbeddingRetriever, HybridRetriever, make_stemmer
from ramcrusher.policy import Candidate, KnapsackPolicy

# Event-category / temporal intent. For "какие мероприятия / афиша / что предстоит" the user
# wants EVENTS, but a community's constitution often out-scores an event on the word "мероприятия"
# (VM finding). When this fires we float kind=event chunks to the top so the flagship query
# doesn't return a community (and doesn't abstain).
_EVENT_INTENT = re.compile(r"мероприят|событи|афиш|анонс|предстоящ|куда\s+(сходить|пойти)", re.I)
# Community intent: "расскажи про сообщество/КВК X" wants the community, not its events/posts.
_COMMUNITY_INTENT = re.compile(r"сообществ|\bквк\b|что за (клуб|сообществ)|про сообществ", re.I)

SYSTEM_PROMPT = (
    "Ты — Atlanty GPT, комьюнити-менеджер бизнес-клуба «Атланты». "
    "Отвечай СТРОГО на русском языке, кратко (1–3 предложения), простым текстом. "
    "Используй ТОЛЬКО факты из контекста ниже. Не добавляй ничего от себя и не рассуждай "
    "сверх этих фактов — закончи ответ сразу после них. "
    "Если ответа в контексте нет — сообщи, что в базе клуба нет информации по этому вопросу. "
    "Без хэштегов, эмодзи, повторов и служебных пометок."
)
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
                      reranker=None, retrieve_k=20, rerank_top=5, rerank_min_score=None):
    """Return (prompt, links). Retrieve WIDE (BM25, retrieve_k), optionally rerank and keep
    only the top `rerank_top` (shrinks the prompt -> cuts prefill/TTFT), then knapsack-pack
    under the token budget. `rerank_min_score` (if set) DROPS reranked chunks below that
    cross-encoder score — weak/irrelevant chunks are removed, and if none survive the context
    is empty so the model abstains ("нет информации"). `domain` = domain_id to keep (empty=all)."""
    scored = store.retrieve_scored(question, k=retrieve_k)
    domain_set = set(domain or [])
    surviving = []                                   # [(chunk, relevance_score)]
    for chunk, sc in scored:
        if domain_set and chunk.domain_id not in domain_set:
            continue
        if sc <= 0:
            continue
        surviving.append((chunk, sc))

    # Query-intent routing: float the kind the user is asking about (events / communities) above
    # equally/near-relevant chunks of other kinds. Sovereign equivalent of QuePasa's query classifier.
    q = question or ""
    boost_kind = "event" if _EVENT_INTENT.search(q) else ("community" if _COMMUNITY_INTENT.search(q) else None)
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
    context = "\n\n".join(ch.text for ch in kept_chunks)
    # links: dedup by (kind, ref_id), best relevance first
    seen, links = set(), []
    for c in sel.kept:
        ch = by_id[id(c)]
        key = (ch.kind, ch.ref_id)
        if ch.ref_id and key not in seen:
            seen.add(key)
            links.append({"kind": ch.kind, "ref_id": ch.ref_id,
                          "title": ch.title or "", "score": round(float(real[id(c)]), 4)})
    return context, links
