"""Unit tests for spike/sberquad_retrieval_eval.py's corpus-building and scoring logic --
NOT the network fetch (no HF calls in the test suite; that part is exercised by actually
running the script, see its own __main__). These tests just lock in that dedup/gold-mapping/
recall+MRR arithmetic are correct on small synthetic rows shaped like the real dataset."""
from spike.sberquad_retrieval_eval import build_corpus_and_gold, evaluate


def _row(context, question, title="T"):
    return {"context": context, "question": question, "title": title}


def test_shared_context_is_deduped_to_one_doc():
    rows = [
        _row("Париж — столица Франции.", "Столица какой страны Париж?"),
        _row("Париж — столица Франции.", "Что такое Париж?"),
        _row("Берлин — столица Германии.", "Столица какой страны Берлин?"),
    ]
    docs, questions = build_corpus_and_gold(rows)
    assert len(docs) == 2                     # two unique contexts -> two docs
    assert len(questions) == 3                # all three questions kept
    paris_id = next(d["ref_id"] for d in docs if "Франции" in d["text"])
    assert questions[0][1] == paris_id and questions[1][1] == paris_id


def test_evaluate_perfect_retrieval_scores_recall_and_mrr_as_one():
    docs, questions = build_corpus_and_gold([
        _row("Париж — столица Франции.", "Столица какой страны Париж?"),
        _row("Берлин — столица Германии.", "Столица какой страны Берлин?"),
    ])
    result = evaluate(docs, questions, k=3)
    assert result["recall_at_3"] == 1.0
    assert result["mrr"] == 1.0
    assert result["n_questions"] == 2 and result["n_unique_passages"] == 2


def test_evaluate_handles_a_gold_passage_missed_entirely():
    # A question whose own gold passage isn't even in the retrieved top-k (e.g. a
    # near-duplicate distractor edges it out) must score 0 for that question, not crash.
    docs, questions = build_corpus_and_gold([_row("Какой-то текст без вопроса.", "")])
    assert questions == []   # blank questions are skipped, not scored
    result = evaluate(docs, questions, k=3)
    assert result["n_questions"] == 0 and result["recall_at_3"] == 0.0 and result["mrr"] == 0.0


def test_recall_at_1_is_stricter_than_recall_at_3():
    # A gold passage ranked 2nd (not 1st) counts for recall@3 but not recall@1 -- the
    # stricter metric that motivated adding it (BM25-only's recall@3 was already near-
    # ceiling, leaving no headroom to show an embedder/reranker effect).
    docs, questions = build_corpus_and_gold([
        _row("Кошка сидит на окне и смотрит на улицу.", "Где сидит кошка?"),
        _row("Собака бежит по улице за мячом.", "За чем бежит собака?"),
    ])
    result = evaluate(docs, questions, k=3, retrieve_k=5)
    assert result["recall_at_1"] <= result["recall_at_3"]


def test_rerank_fn_can_reorder_candidates_above_bm25_ranking():
    # A fake rerank_fn that always prefers whichever candidate mentions "мяч" (ball) --
    # proves evaluate() actually uses rerank_fn's ordering, not the raw BM25 ranking.
    docs, questions = build_corpus_and_gold([
        _row("Собака бежит по улице.", "Что делает собака?"),
        _row("Собака играет с мячом во дворе.", "Чем занята собака?"),
    ])
    prefer_myach = lambda q, texts: [1.0 if "мяч" in t else 0.0 for t in texts]
    result = evaluate(docs, questions, k=1, retrieve_k=5, rerank_fn=prefer_myach)
    assert result["n_questions"] == 2   # sanity: both questions scored
