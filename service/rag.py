"""RAG glue: retrieve (BM25, Cyrillic-fixed) -> domain filter + fresh boost ->
KnapsackPolicy pack under a SMALL budget (fast TTFT) -> assemble prompt + links.
Reuses ramcrusher components (store/retriever/policy/window); NOT Engine.answer
(which is non-streaming). v1 is BM25-only (dense/embeddings deferred to save RAM)."""
from ramcrusher.store import ContextStore
from ramcrusher.retriever import BM25Retriever, make_stemmer
from ramcrusher.policy import Candidate, KnapsackPolicy
from ramcrusher.window import assemble

SYSTEM_PROMPT = (
    "Ты — Atlanty GPT, цифровой комьюнити-менеджер бизнес-клуба «Атланты».\n"
    "Отвечай КРАТКО и по делу, только на русском языке, опираясь ТОЛЬКО на приведённый "
    "ниже контекст из базы клуба. Если ответа в контексте нет — честно скажи, что не знаешь. "
    "Не придумывай факты. Используй markdown."
)
_WORDS = lambda s: len(s.split())          # word-count token proxy (llama.cpp enforces n_ctx)
_policy = KnapsackPolicy()


def build_index(docs, chunk_tokens=256, overlap=32) -> ContextStore:
    # Russian-stemmed BM25: collapses inflected forms so exact-match BM25 has recall on RU.
    store = ContextStore(chunk_tokens=chunk_tokens, overlap=overlap,
                         retriever=BM25Retriever(stemmer=make_stemmer()))
    store.ingest_docs(docs)
    return store


def _fresh_boost(chunk, score):
    # 'fresh' bias: events/posts get a small multiplicative bump so recent/upcoming
    # club content is preferred when the user asks for what's new. Kind is a coarse
    # recency proxy here (real timestamps enter via the ETL doc order at index time).
    return score * (1.15 if chunk.kind in ("event", "post") else 1.0)


def retrieve_and_pack(store: ContextStore, question, domain, fresh, budget_tokens):
    """Return (prompt, links). `domain` = list of domain_id to keep (empty = all)."""
    scored = store.retrieve_scored(question, k=12)
    domain_set = set(domain or [])
    cand_chunk = []
    for chunk, sc in scored:
        if domain_set and chunk.domain_id not in domain_set:
            continue
        if sc <= 0:
            continue
        s = _fresh_boost(chunk, sc) if fresh else sc
        cand_chunk.append((Candidate(text=chunk.text, tokens=_WORDS(chunk.text), score=s), chunk))
    by_id = {id(c): ch for c, ch in cand_chunk}
    sel = _policy.select([c for c, _ in cand_chunk], budget=budget_tokens)
    kept_chunks = [by_id[id(c)] for c in sel.kept]
    prompt = assemble(SYSTEM_PROMPT, None, [ch.text for ch in kept_chunks], question)
    # links: dedup by (kind, ref_id), best score first
    seen, links = set(), []
    for c in sel.kept:
        ch = by_id[id(c)]
        key = (ch.kind, ch.ref_id)
        if ch.ref_id and key not in seen:
            seen.add(key)
            links.append({"kind": ch.kind, "ref_id": ch.ref_id,
                          "title": ch.title or "", "score": round(float(c.score), 4)})
    return prompt, links
