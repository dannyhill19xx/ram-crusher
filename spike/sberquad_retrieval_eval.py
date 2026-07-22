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


def evaluate(docs, questions, k=3, retrieve_k=10):
    store = build_index(docs)
    hits_at_k = 0
    reciprocal_ranks = []
    for question, gold_ref_id in questions:
        hits = store.retrieve_scored(question, k=retrieve_k)
        ranked_ref_ids = [chunk.ref_id for chunk, _score in hits]
        if gold_ref_id in ranked_ref_ids[:k]:
            hits_at_k += 1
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
        "mrr": sum(reciprocal_ranks) / n if n else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-questions", type=int, default=500)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    print(f"[sberquad-eval] fetching {args.n_questions} validation rows from {DATASET}...",
          flush=True)
    rows = _fetch_rows(args.n_questions)
    docs, questions = build_corpus_and_gold(rows)
    print(f"[sberquad-eval] {len(questions)} questions over {len(docs)} unique passages "
          f"(some questions share a passage, as in the source dataset)", flush=True)

    result = evaluate(docs, questions, k=args.k)
    print(f"[sberquad-eval] recall@{args.k} = {result[f'recall_at_{args.k}']:.3f}   "
          f"MRR = {result['mrr']:.3f}   (n={result['n_questions']}, "
          f"{result['n_unique_passages']} unique passages, BM25-only)", flush=True)


if __name__ == "__main__":
    main()
