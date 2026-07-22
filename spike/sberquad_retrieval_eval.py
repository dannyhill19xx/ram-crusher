"""Independent retrieval-quality check against SberQuAD (Sberbank/DeepPavlov's public RU
reading-comprehension benchmark, arXiv:1912.09723, HF `kuznetsoffandrey/sberquad`) -- the
prior recall@3 numbers in docs/POSITIONING-AND-FOCUS.md (0.70/1.00 naive-vs-sovereign) all
compare RAM Crusher's own configs against each other, on a self-authored 10-query corpus.
This is the same recall@3/MRR methodology run against public third-party data nobody at
this project wrote, to answer "is this just your own eval?" honestly.

Setup: SberQuAD's validation split (5,036 QA pairs) is SQuAD-shaped -- (context paragraph,
question, answer-in-context). Many questions share one context (several questions per
paragraph). We dedupe contexts into a corpus (one doc per unique paragraph) and treat each
question's OWN source paragraph as the single gold relevant document -- exactly analogous
to spike/atlanty_vs_naive_baseline_eval.py's methodology, just on external data instead of
our own content.

Honest scope: BM25-only (service/rag.py's shipped default; dense/hybrid needs
sentence-transformers, not installed in this environment -- would only be expected to help,
not hurt, recall, so this is a conservative/lower-bound reading of the shipped product's
retrieval quality, not an inflated one). No LLM/generation is evaluated here, retrieval only.

Run: python -m spike.sberquad_retrieval_eval [--n-questions 500]
"""
import argparse
import json
import time
import urllib.request
import urllib.error

from service.rag import build_index

DATASET = "kuznetsoffandrey/sberquad"
CONFIG = "sberquad"
SPLIT = "validation"
PAGE_SIZE = 100


def _fetch_page(url: str, max_retries: int = 5) -> dict:
    delay = 2.0
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as ex:
            if ex.code != 429 or attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def _fetch_rows(n_questions: int) -> list[dict]:
    rows = []
    offset = 0
    while len(rows) < n_questions:
        length = min(PAGE_SIZE, n_questions - len(rows))
        url = (f"https://datasets-server.huggingface.co/rows?dataset={DATASET.replace('/', '%2F')}"
               f"&config={CONFIG}&split={SPLIT}&offset={offset}&length={length}")
        data = _fetch_page(url)
        page = [row["row"] for row in data["rows"]]
        if not page:
            break
        rows.extend(page)
        offset += length
        time.sleep(0.3)   # be polite to the shared datasets-server API
    return rows


def build_corpus_and_gold(rows: list[dict]):
    """Dedupe contexts -> one doc per unique paragraph; each question's gold is the
    ref_id of ITS OWN source paragraph (may share a doc with other questions)."""
    ctx_to_id = {}
    docs = []
    questions = []
    for row in rows:
        ctx = row["context"]
        if ctx not in ctx_to_id:
            ref_id = f"CTX{len(ctx_to_id)}"
            ctx_to_id[ctx] = ref_id
            docs.append({"text": ctx, "kind": "passage", "ref_id": ref_id,
                        "domain_id": "", "title": row.get("title") or ref_id})
        if row["question"].strip():
            questions.append((row["question"], ctx_to_id[ctx]))
    return docs, questions


def evaluate(docs, questions, k=3, retrieve_k=10, embed_fns=None, dense_weight=0.7,
            rerank_fn=None):
    """embed_fns=(doc_embed, query_embed) switches build_index to hybrid BM25+dense
    (service/rag.py). None (default) is the shipped BM25-only baseline. Reports
    recall@1 too, not just recall@3 -- at BM25-only's already-high recall@3 (~0.96) the
    top-3 metric has little headroom left to show a hybrid/embedder improvement; recall@1
    is a stricter, more sensitive probe of the same effect.

    rerank_fn(query, texts) -> scores, if given, reorders each query's top-`retrieve_k`
    BM25/hybrid candidates before scoring -- most SberQuAD top-1 misses have the gold
    passage sitting at rank 2-3 already (same-article near-duplicates out-competing it
    lexically), which is exactly the failure mode a cross-encoder reranker targets."""
    store = build_index(docs, embed_fns=embed_fns, dense_weight=dense_weight)
    hits_at_k = 0
    hits_at_1 = 0
    reciprocal_ranks = []
    for question, gold_ref_id in questions:
        hits = store.retrieve_scored(question, k=retrieve_k)
        if rerank_fn is not None and hits:
            chunks = [c for c, _score in hits]
            scores = rerank_fn(question, [c.text for c in chunks])
            hits = sorted(zip(chunks, scores), key=lambda p: p[1], reverse=True)
        ranked_ref_ids = [chunk.ref_id for chunk, _score in hits]
        if gold_ref_id in ranked_ref_ids[:k]:
            hits_at_k += 1
        if ranked_ref_ids[:1] == [gold_ref_id]:
            hits_at_1 += 1
        try:
            rank = ranked_ref_ids.index(gold_ref_id) + 1
            reciprocal_ranks.append(1.0 / rank)
        except ValueError:
            reciprocal_ranks.append(0.0)
    n = len(questions)
    return {
        "n_questions": n,
        "n_unique_passages": len(docs),
        f"recall_at_{k}": hits_at_k / n if n else 0.0,
        "recall_at_1": hits_at_1 / n if n else 0.0,
        "mrr": sum(reciprocal_ranks) / n if n else 0.0,
    }


def _frida_embed_fns():
    """ai-forever/FRIDA -- a RU-native (FRED-T5 encoder) embedder, NOT in fastembed's supported
    list (service/embed.py can't load it), so this loads it directly via sentence-transformers.
    Asymmetric like E5: FRIDA uses named prompts ("search_document"/"search_query") rather than
    a raw text prefix -- distinct from every embedder tested so far, all of which were generic
    multilingual models with no RU-specific pretraining."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("ai-forever/FRIDA")

    def doc_embed(text):
        return model.encode(text, prompt_name="search_document").tolist()

    def query_embed(text):
        return model.encode(text, prompt_name="search_query").tolist()

    return doc_embed, query_embed


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-questions", type=int, default=500)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--embed-model", default=None,
                    help="e.g. intfloat/multilingual-e5-large, or 'frida' for ai-forever/FRIDA "
                         "(loaded via sentence-transformers, not fastembed) -- omit for BM25-only")
    ap.add_argument("--reranker-model", default=None,
                    help="'flashrank' for the shipped default (service/rerank.py, ONNX INT8), or "
                         "a sentence-transformers CrossEncoder model, e.g. BAAI/bge-reranker-v2-m3")
    args = ap.parse_args()

    print(f"[sberquad-eval] fetching {args.n_questions} validation rows from {DATASET}...",
          flush=True)
    rows = _fetch_rows(args.n_questions)
    docs, questions = build_corpus_and_gold(rows)
    print(f"[sberquad-eval] {len(questions)} questions over {len(docs)} unique passages "
          f"(some questions share a passage, as in the source dataset)", flush=True)

    embed_fns = None
    label = "BM25-only"
    if args.embed_model == "frida":
        embed_fns = _frida_embed_fns()
        label = "hybrid BM25+dense (ai-forever/FRIDA)"
    elif args.embed_model:
        from service.embed import make_embedder
        embed_fns = make_embedder(args.embed_model)
        label = f"hybrid BM25+dense ({args.embed_model})"

    rerank_fn = None
    if args.reranker_model == "flashrank":
        from service.rerank import make_reranker
        rerank_fn = make_reranker()._fn      # the shipped default (ONNX INT8, ~0.4s/10 candidates)
        label += " + reranker (shipped FlashRank default)"
    elif args.reranker_model:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(args.reranker_model)
        rerank_fn = lambda q, texts: ce.predict([(q, t) for t in texts])
        label += f" + reranker ({args.reranker_model})"

    result = evaluate(docs, questions, k=args.k, embed_fns=embed_fns, rerank_fn=rerank_fn)
    print(f"[sberquad-eval] recall@1 = {result['recall_at_1']:.3f}   "
          f"recall@{args.k} = {result[f'recall_at_{args.k}']:.3f}   "
          f"MRR = {result['mrr']:.3f}   (n={result['n_questions']}, "
          f"{result['n_unique_passages']} unique passages, {label})", flush=True)


if __name__ == "__main__":
    main()
