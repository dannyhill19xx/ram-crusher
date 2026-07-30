"""Why does the right CONTRACT get retrieved but the answering CLAUSE not reach the prompt?

Measured (spike/chunk_granularity_eval.py, 2026-07-30): on multi-clause RU contracts, document
hit rate is 0.47-0.72 but grounding rate peaks at 0.406 — ~60% of clause questions never see the
value that answers them, at any chunk size. Chunk tuning is not the lever.

Hypothesis under test: a clause query mixes two selectors — one that identifies the DOCUMENT
("договор на 100000 рублей") and one that identifies the CLAUSE ("какая неустойка"). A single
flat retrieval pass conflates them, and the document selector wins lexically, so the retrieved
chunk is the *cost* clause of the right contract rather than the *penalty* clause.

Three patterns compared, all implementable without a model call:

  flat          the current behaviour: rank all chunks globally, pack the best under budget
  focus         two-stage: identify the top document from stage-1 scores, then spend the WHOLE
                budget on that document's best chunks. Trades cross-document recall for
                within-document coverage.
  focus+clause  same, but stage 2 re-ranks the focused document's chunks against the query with
                the document-selector terms REMOVED (the amount), so the clause terms decide.

Run: PYTHONIOENCODING=utf-8 python -m spike.clause_grounding_patterns
"""
import re
import sys

from bench.ru_eval import (assert_markers_unambiguous, build_long_corpus, build_long_queries,
                           marker_found)
from ramcrusher.policy import Candidate, KnapsackPolicy
from service.embed import make_embedder
from service.rag import build_index

BUDGET = 448
SIZES = (48, 96, 192)
_policy = KnapsackPolicy()
_AMOUNT = re.compile(r"\b\d{4,}\b")           # the document selector in these queries


def _pack(chunks_scored, budget, count):
    """Knapsack-pack (chunk, score) pairs under a REAL-token budget; returns the context text."""
    cands, by_id = [], {}
    n = len(chunks_scored)
    for idx, (chunk, _score) in enumerate(chunks_scored):
        cand = Candidate(text=chunk.text, tokens=count(chunk.text), score=float(n - idx))
        cands.append(cand)
        by_id[id(cand)] = chunk
    sel = _policy.select(cands, budget=budget)
    return "\n\n".join(by_id[id(c)].text for c in sel.kept)


def _ranked(store, query, k=20):
    scored = store.retrieve_scored(query, k=k)
    return [(c, s) for c, s in scored if s > 0]


def flat(store, query, count):
    return _pack(_ranked(store, query)[:5], BUDGET, count)


def focus(store, query, count, strip_selector=False):
    ranked = _ranked(store, query)
    if not ranked:
        return ""
    top_doc = ranked[0][0].ref_id
    if strip_selector:
        # Re-rank WITHIN the document using only the clause terms: the amount already did its job
        # of picking the document, and leaving it in keeps pulling the cost clause to the top.
        inner_q = _AMOUNT.sub(" ", query)
        inner = [(c, s) for c, s in _ranked(store, inner_q, k=50) if c.ref_id == top_doc]
        if inner:
            return _pack(inner, BUDGET, count)
    same = [(c, s) for c, s in _ranked(store, query, k=50) if c.ref_id == top_doc]
    return _pack(same or ranked[:5], BUDGET, count)


_CLAUSE_SPLIT = re.compile(r"(?=(?:^|\s)\d{1,3}\.\s)")


_MONEY = re.compile(r"\b\d{4,}\s*(?:руб|рубл)", re.IGNORECASE)


def doc_anchor(doc, max_words=18):
    """A deterministic situating prefix for every chunk of `doc` — no model call.

    Why: clause-level splitting measurably destroyed grounding (0.406 -> 0.188) because the
    answering clause's chunk no longer contains the DOCUMENT SELECTOR the query uses ("договор на
    100000 рублей"). The anchor puts identity back into every chunk, which is what Contextual
    Retrieval does; the LLM-generated version is expensive on CPU, and for structured documents the
    identity is already in the text.

    Heuristic, in production-implementable order: the title, plus the first sentence that carries a
    currency amount (a contract's natural identifier), else the opening sentence. Truncated so the
    anchor never dominates the clause it is annotating.
    """
    title = (doc.get("title") or "").strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc["text"]) if s.strip()]
    ident = next((s for s in sentences if _MONEY.search(s)), sentences[0] if sentences else "")
    ident = " ".join(ident.split()[:max_words])
    return f"{title}. {ident}".strip()


def clause_split_docs(docs, max_words=64, anchor=False):
    """Split each document on its NUMBERED CLAUSE boundaries instead of a fixed word window.

    The measured reason (see module docstring + the flat/focus table): inside a near-uniform
    contract, retrieval scores barely discriminate clauses, so a fixed-window chunk mixes the
    answering clause with unrelated boilerplate and its distinctive terms get diluted. One clause
    per chunk makes "неустойка" the dominant term of exactly the chunk that answers a penalty
    question. Legal text is *already* structured this way; a word-count splitter throws that
    structure away.

    Emitted as separate documents (one per clause) so the existing indexer needs no changes; the
    ref_id is preserved so document-level attribution still works.
    """
    out = []
    for d in docs:
        parts = [p.strip() for p in _CLAUSE_SPLIT.split(d["text"]) if p.strip()]
        merged, buf = [], ""
        for p in parts:
            if buf and len((buf + " " + p).split()) > max_words:
                merged.append(buf)
                buf = p
            else:
                buf = f"{buf} {p}".strip()
        if buf:
            merged.append(buf)
        lead = doc_anchor(d) if anchor else None
        for j, text in enumerate(merged):
            body = f"{lead} {text}" if lead else text
            out.append({**d, "text": body, "ref_id": d["ref_id"],
                        "title": f"{d.get('title','')} (п. {j + 1})"})
    return out


def main():
    from llama_cpp import Llama
    model = sys.argv[1] if len(sys.argv) > 1 else "models/qwen2.5-3b-instruct-q4_k_m.gguf"
    vocab = Llama(model_path=model, vocab_only=True, verbose=False)
    count = lambda t: len(vocab.tokenize(t.encode(), add_bos=False))

    docs, facts = build_long_corpus(12)
    queries = build_long_queries(facts)
    assert_markers_unambiguous(docs, queries)
    embed = make_embedder()

    print(f"{len(queries)} clause queries over {len(docs)} contracts, budget {BUDGET} tokens\n")
    print(f"{'chunk':>6}  {'pattern':<14}{'grounded':>10}{'ctx tok':>9}{'per-clause grounding'}")
    print("-" * 76)
    for size in SIZES:
        store = build_index(docs, chunk_tokens=size, overlap=min(16, size // 4), embed_fns=embed)
        for name, fn in (("flat", lambda s, q: flat(s, q, count)),
                         ("focus", lambda s, q: focus(s, q, count)),
                         ("focus+clause", lambda s, q: focus(s, q, count, strip_selector=True))):
            hit, toks, per_clause = 0, [], {}
            for q, _gold, clause, marker in queries:
                ctx = fn(store, q)
                ok = marker_found(marker, ctx)
                hit += 1 if ok else 0
                toks.append(count(ctx))
                b = per_clause.setdefault(clause, [0, 0])
                b[1] += 1
                b[0] += 1 if ok else 0
            rate = hit / len(queries)
            detail = " ".join(f"{c[:6]}={v[0]}/{v[1]}" for c, v in sorted(per_clause.items()))
            print(f"{size:>6}  {name:<14}{rate:>10.3f}{sum(toks)/len(toks):>9.0f}  {detail}")
    print("-" * 76)

    # Two candidate fixes for the positional failure, measured against the same budget.
    print("\nCANDIDATE FIXES")
    print(f"{'config':<34}{'grounded':>10}{'ctx tok':>9}  per-clause")
    print("-" * 76)

    def evaluate(store, budget, label, fn=None):
        hit, toks, per = 0, [], {}
        for q, _gold, clause, marker in queries:
            ctx = (fn(store, q) if fn else
                   _pack(_ranked(store, q)[:8], budget, count))
            ok = marker_found(marker, ctx)
            hit += 1 if ok else 0
            toks.append(count(ctx))
            b = per.setdefault(clause, [0, 0]); b[1] += 1; b[0] += 1 if ok else 0
        detail = " ".join(f"{c[:6]}={v[0]}/{v[1]}" for c, v in sorted(per.items()))
        print(f"{label:<34}{hit/len(queries):>10.3f}{sum(toks)/len(toks):>9.0f}  {detail}")

    # (a) does the WHOLE document fit? upper bound on what budget alone can buy
    big = build_index(docs, chunk_tokens=400, overlap=0, embed_fns=embed)
    evaluate(big, 900, "whole-document, budget 900")

    # (b) clause-aware splitting at the production budget
    cdocs = clause_split_docs(docs, max_words=64)
    cstore = build_index(cdocs, chunk_tokens=256, overlap=0, embed_fns=embed)
    print(f"   (clause split: {len(docs)} docs -> {len(cstore.chunks)} clause chunks)")
    evaluate(cstore, BUDGET, "clause-aware split, budget 448")
    evaluate(cstore, BUDGET, "clause-aware + focus, budget 448",
             fn=lambda s, q: focus(s, q, count))

    # (c) clause-aware splitting WITH a deterministic document anchor on every chunk -- the
    # combination the two refutations point at: clause granularity for precision, anchor for
    # document identification.
    adocs = clause_split_docs(docs, max_words=64, anchor=True)
    astore = build_index(adocs, chunk_tokens=256, overlap=0, embed_fns=embed)
    print(f"   (anchored split: {len(astore.chunks)} chunks, "
          f"anchor = {doc_anchor(docs[0])[:60]!r}...)")
    evaluate(astore, BUDGET, "clause+anchor, budget 448")
    evaluate(astore, BUDGET, "clause+anchor+focus, budget 448",
             fn=lambda s, q: focus(s, q, count))
    evaluate(astore, 224, "clause+anchor, budget 224 (half)")
    print("-" * 76)


if __name__ == "__main__":
    main()
