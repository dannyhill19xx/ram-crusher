"""Does chunk granularity control grounding? Measured on realistic long RU contracts.

Motivation (measured 2026-07-29/30): the production default `chunk_tokens=256` is 256 *words*,
which on Russian legal text is ~647 real tokens — larger than the entire `RAG_CONTEXT_TOKENS=448`
budget. So every chunk is oversized, only the clip-fallback keeps the context non-empty, and the
model sees one truncated clause instead of the clause that answers the question.

This experiment sweeps chunk size and measures the quantity that matters: does the ANSWERING
VALUE reach the prompt (`grounding_rate`), and how many tokens were spent to get it there. Both
are computed with the model's real tokenizer, not a word proxy.

Run: PYTHONIOENCODING=utf-8 python -m spike.chunk_granularity_eval
"""
import sys

from bench.ru_eval import (assert_markers_unambiguous, build_long_corpus, build_long_queries,
                           score_grounding)
from service.embed import make_embedder
from service.rag import build_index, retrieve_and_pack

BUDGET = 448
SIZES = (48, 64, 96, 128, 192, 256)


def main():
    from llama_cpp import Llama
    model = sys.argv[1] if len(sys.argv) > 1 else "models/qwen2.5-3b-instruct-q4_k_m.gguf"
    vocab = Llama(model_path=model, vocab_only=True, verbose=False)
    count = lambda t: len(vocab.tokenize(t.encode(), add_bos=False))

    docs, facts = build_long_corpus(12)
    queries = build_long_queries(facts)
    assert_markers_unambiguous(docs, queries)   # fail loudly rather than inflate grounding
    embed = make_embedder()
    print(f"{len(docs)} contracts (~{count(docs[0]['text'])} tokens each), "
          f"{len(queries)} clause queries, budget {BUDGET} real tokens\n")
    print(f"{'chunk':>7}{'chunks':>8}{'tok/chunk':>11}{'grounded':>10}{'doc hit':>9}"
          f"{'ctx tok':>9}{'tok/hit':>9}")
    print("-" * 63)

    rows = []
    for size in SIZES:
        overlap = min(16, size // 4)
        store = build_index(docs, chunk_tokens=size, overlap=overlap, embed_fns=embed)
        contexts, ranked = [], []
        for q, _gold, _clause, _marker in queries:
            ctx, links = retrieve_and_pack(store, q, domain=[], fresh=False,
                                           budget_tokens=BUDGET, retrieve_k=20, rerank_top=5,
                                           token_count_fn=count)
            contexts.append(ctx)
            ranked.append([l["ref_id"] for l in links])
        s = score_grounding(contexts, queries, ranked_per_query=ranked, token_count_fn=count)
        tok_per_chunk = count(store.chunks[0].text)
        rows.append((size, s))
        print(f"{size:>7}{len(store.chunks):>8}{tok_per_chunk:>11}"
              f"{s['grounding_rate']:>10.3f}{s['doc_hit_rate']:>9.3f}"
              f"{s['context_tokens']:>9.0f}{s['tokens_per_hit']:>9.0f}")

    print("-" * 63)
    best = max(rows, key=lambda r: r[1]["grounding_rate"])
    cheap = min((r for r in rows if r[1]["grounding_rate"] > 0),
                key=lambda r: r[1]["tokens_per_hit"])
    print(f"best grounding : chunk={best[0]} -> {best[1]['grounding_rate']:.3f}")
    print(f"best efficiency: chunk={cheap[0]} -> {cheap[1]['tokens_per_hit']:.0f} tokens per "
          f"grounded answer")
    print("NOTE: doc_hit_rate near 1.0 while grounding_rate is low = the right CONTRACT was "
          "retrieved but the answering CLAUSE never reached the prompt. That gap is what chunk "
          "granularity controls, and document-level recall cannot see it.")


if __name__ == "__main__":
    main()
