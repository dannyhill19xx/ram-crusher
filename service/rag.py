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
from service.structure import clause_numbers_in

_WORDS = lambda s: len(s.split())
_policy = KnapsackPolicy()

# Measured on the club corpus with the Qwen2.5 tokenizer (2026-07-29): 138 words -> 444
# tokens. Russian is token-expensive on a non-RU-dense tokenizer, so the historical
# word-count proxy under-counts the budget by ~3x. Used only as a LAST-RESORT default when
# neither an exact counter nor a calibrated ratio is supplied; calibrate per corpus+model
# with calibrate_tokens_per_word() instead of trusting this constant.
RU_TOKENS_PER_WORD_FALLBACK = 3.2


def calibrate_tokens_per_word(texts, token_count_fn):
    """Measure this corpus+tokenizer's real tokens-per-word ratio. Returns None for an
    empty corpus rather than a fake 1.0 — an uncalibrated ratio must be visibly absent."""
    words = tokens = 0
    for text in texts:
        w = len(text.split())
        if not w:
            continue
        words += w
        tokens += token_count_fn(text)
    return (tokens / words) if words else None


def _cost_of(text, token_count_fn, tokens_per_word):
    """Cost of arbitrary text in the budget's unit (no chunk to memoise on)."""
    if token_count_fn is not None:
        return int(token_count_fn(text))
    if tokens_per_word:
        return max(1, int(round(_WORDS(text) * tokens_per_word)))
    return _WORDS(text)


def _truncate_to_budget(text, budget, token_count_fn, tokens_per_word):
    """Longest whitespace-word prefix of `text` whose cost fits `budget` ("" if even one
    word does not). Words are the cut unit so the clip never lands mid-token and the text
    stays readable; the search is a bisection over word count, so an exact tokenizer is
    called O(log n) times rather than once per word."""
    words = text.split()
    if not words:
        return ""
    if _cost_of(text, token_count_fn, tokens_per_word) <= budget:
        return text
    lo, hi = 0, len(words)                 # invariant: lo words fit (or lo==0), hi does not
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if _cost_of(" ".join(words[:mid]), token_count_fn, tokens_per_word) <= budget:
            lo = mid
        else:
            hi = mid
    if lo == 0:
        # Even the first word overruns the budget: nothing honest fits.
        return "" if _cost_of(words[0], token_count_fn, tokens_per_word) > budget else words[0]
    return " ".join(words[:lo])


def _chunk_cost(chunk, token_count_fn, tokens_per_word):
    """Cost of a chunk in the budget's unit, most-accurate source first.

    1. `token_count_fn` -> EXACT model tokens, memoised on the chunk (one tokenizer call per
       chunk for the life of the index, so per-query cost is zero after warm-up).
    2. `tokens_per_word` -> calibrated estimate, no tokenizer needed.
    3. neither -> raw word count (historical behaviour; the budget then means WORDS).
    """
    if token_count_fn is not None:
        if chunk.n_tokens is None:
            chunk.n_tokens = int(token_count_fn(chunk.text))
        return chunk.n_tokens
    if tokens_per_word:
        return max(1, int(round(_WORDS(chunk.text) * tokens_per_word)))
    return _WORDS(chunk.text)


def build_index(docs, chunk_tokens=256, overlap=32, embed_fns=None,
                dense_weight=0.7, sparse_weight=1.0, dense_abstain_floor=None) -> ContextStore:
    """BM25 (Russian-stemmed) index by default. If `embed_fns=(doc_embed, query_embed)` is
    given, build a HYBRID retriever (BM25 + dense) fused with RRF (k0=60) — dense recovers
    paraphrase/synonym hits BM25 misses; BM25 keeps the edge on RU proper nouns/codes (hence
    sparse_weight >= dense_weight). The query-adaptive gate skips a component with no signal."""
    bm25 = BM25Retriever(stemmer=make_stemmer())
    if embed_fns is not None:
        doc_embed, query_embed = embed_fns
        dense = EmbeddingRetriever(embed_fn=doc_embed, query_embed_fn=query_embed)
        # dense_abstain_floor restores the ability to say "nothing matched", which plain RRF
        # destroys: rank fusion gives every chunk a positive score, so the caller's score>0
        # filter never fires. Measured (bench/ru_eval.py, 70 docs / 10 unanswerable queries):
        # abstain precision 0.667 BM25-only -> 0.000 hybrid -> 0.700 with the floor, at no cost
        # to answerable recall. None keeps the previous (never-abstain) behaviour.
        min_scores = None if dense_abstain_floor is None else [1e-9, dense_abstain_floor]
        retriever = HybridRetriever([(bm25, sparse_weight), (dense, dense_weight)],
                                    fusion="rrf", k0=60, adaptive=True, min_scores=min_scores)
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
                      intent_rules=(), token_count_fn=None, tokens_per_word=None):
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
    just doesn't pass any, and retrieval falls back to pure relevance order.

    `budget_tokens` is spent in whichever unit the cost source implies, so pick one
    deliberately: pass `token_count_fn` (e.g. service.llm.make_token_counter) for a budget in
    REAL model tokens, `tokens_per_word` for a calibrated estimate, or neither to keep the
    historical word-count behaviour. This matters more than it looks — on Russian the two units
    differ ~3x (measured), and prefill (hence TTFT) is linear in real tokens, not in words."""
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
        cost = _chunk_cost(chunk, token_count_fn, tokens_per_word)
        cand = Candidate(text=chunk.text, tokens=cost, score=pack_score)
        cand_chunk.append((cand, chunk)); real[id(cand)] = rel
    by_id = {id(c): ch for c, ch in cand_chunk}
    sel = _policy.select([c for c, _ in cand_chunk], budget=budget_tokens)
    kept = list(sel.kept)
    clipped_text = {}
    if not kept and cand_chunk and budget_tokens > 0:
        # A budget must CLIP, not annihilate. KnapsackPolicy drops every item that exceeds the
        # budget, so a single relevant chunk larger than the whole budget yields an empty
        # context and the model answers "нет информации" while the evidence sits right there.
        # This was masked while the budget was counted in words (~3x smaller than real tokens
        # on Russian): at the production defaults chunk_tokens=256 words is ~586 real tokens,
        # i.e. bigger than a 448-token budget, so truthful accounting turns EVERY answer into
        # an abstain. Keep the best candidate, truncated to fit — losing a chunk's tail beats
        # losing the answer.
        best_cand, best_chunk = max(cand_chunk, key=lambda pair: pair[0].score)
        clipped = _truncate_to_budget(best_chunk.text, budget_tokens,
                                      token_count_fn, tokens_per_word)
        if clipped:
            kept = [best_cand]
            clipped_text[id(best_cand)] = clipped
    kept_chunks = [(by_id[id(c)], clipped_text.get(id(c))) for c in kept]
    # Return only the retrieved CONTEXT block; the caller passes (system, context, question)
    # to the chat template so the model gets proper role turns (no prompt leak / looping).
    # Page-level provenance (P0): when a chunk carries a page, prefix it with a citation tag so the
    # model can attribute claims to "стр. N" of a specific document; unpaged chunks are unchanged.
    def _cite(ch):
        return f"[{ch.title or ch.source}, стр. {ch.page}] " if ch.page is not None else ""
    context = "\n\n".join(_cite(ch) + (text if text is not None else ch.text)
                          for ch, text in kept_chunks)
    # links: dedup by (kind, ref_id), best relevance first; carry page for a page-level citation
    seen, links = set(), []
    for c in kept:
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


def search_clauses(store: ContextStore, query, k=10, kinds=(), domain=()):
    """Return the matching PARTS with their coordinates, ranked — the search seam.

    Distinct from retrieve_and_pack, which packs prompt text for generation under a budget. Here
    the caller is a human reading results, so nothing is packed or truncated: each hit carries
    where it came from (`doc_id`, `page`, `clause_nums`) so the UI can cite it and open the
    document at that place.

    Hits with score <= 0 are dropped rather than ranked. An empty list is the honest answer to a
    query the archive cannot serve; padding it with the least-irrelevant part is how a retriever
    invites confabulation (measured 2026-07-30: hybrid RRF scores every chunk > 0, which destroyed
    the abstain path entirely).

    Filters, then truncates to `k` — not the reverse. `retrieve_scored` already scores and sorts
    every chunk in the index, so asking it for the whole index costs only the final slice; an
    over-fetch multiple like the old `k*3` would silently return fewer than `k` whenever `kinds`/
    `domain` is narrow enough to drop most of a smaller window, and the caller has no way to tell
    "no more matches exist" from "the window was too small".

    `text` and `clause_nums` describe the QUOTATION, not the indexed string. Retrieval may score a
    chunk whose text was augmented to make it findable (Chunk.quote holds the source's own words
    for that span; see ramcrusher/store.py). Scoring reads `chunk.text` as it always has, but a hit
    is read by a human and pasted into a document, so both the wording returned and the clause
    numbers derived from it come from `chunk.quote` when the two differ. Deriving `clause_nums`
    from the augmented text instead put a citation on screen that named neither the clause the
    reader could see first nor, in one shipped case, any clause the body actually showed.
    """
    kind_set, domain_set = set(kinds or ()), set(domain or ())
    out = []
    for chunk, score in store.retrieve_scored(query, k=len(store) or k):
        if score <= 0:
            continue
        if kind_set and chunk.kind not in kind_set:
            continue
        if domain_set and chunk.domain_id not in domain_set:
            continue
        quote = chunk.text if chunk.quote is None else chunk.quote
        out.append({
            "doc_id": chunk.ref_id,
            "title": chunk.title or chunk.source,
            "kind": chunk.kind,
            "page": chunk.page,
            "clause_nums": clause_numbers_in(quote),
            "text": quote,
            "score": float(score),
        })
        if len(out) >= k:
            break
    return out
