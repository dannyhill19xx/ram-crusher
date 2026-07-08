"""Variant B / hybrid retrieval: measure BM25-only vs HYBRID (BM25 + dense, RRF) Russian recall,
including a PARAPHRASE query that shares no word-stems with the answer (where lexical BM25 fails
and dense recovers). Uses the real fastembed multilingual embedder.
Run: PYTHONIOENCODING=utf-8 python -m spike.atlanty_hybrid_eval"""
from service.rag import build_index
from service.embed import make_embedder

# Distractors FIRST + the investment answer LAST, so a 0-score BM25 result can't luck into
# top-3 by index order — a recall difference then reflects real retrieval, not tie-breaks.
DOCS = [
    {"text": "Расписание бассейна и столовой клуба на выходные дни.",
     "kind": "post", "ref_id": "X1", "domain_id": "D1", "title": "Быт"},
    {"text": "Правила парковки на территории клуба и порядок въезда гостей.",
     "kind": "post", "ref_id": "X2", "domain_id": "D1", "title": "Парковка"},
    {"text": "Митап по нетворкингу для резидентов в четверг в 19:00 в Москве, спикер Анна Иванова.",
     "kind": "event", "ref_id": "E1", "domain_id": "D1", "title": "Митап"},
    {"text": "КВК Маркетинг: сообщество, помогаем расти и делимся клиентами.",
     "kind": "community", "ref_id": "D1", "domain_id": "D1", "title": "КВК Маркетинг"},
    {"text": "Мастер-класс по публичным выступлениям и ораторскому мастерству для участников.",
     "kind": "event", "ref_id": "E2", "domain_id": "D1", "title": "Ораторика"},
    {"text": "Клубная библиотека: как записаться и правила возврата книг.",
     "kind": "post", "ref_id": "X3", "domain_id": "D1", "title": "Библиотека"},
    {"text": "Эксперт по венчурным инвестициям помогает резидентам клуба готовить раунды, "
             "оценку компании и переговоры с фондами.",
     "kind": "post", "ref_id": "P9", "domain_id": "D1", "title": "Инвестиции"},
]
# Each: query -> gold ref_id. The LAST is a paraphrase (no shared stems with P9's text).
GOLD = [
    ("когда митап по нетворкингу", "E1"),
    ("ценности сообщества маркетинга", "D1"),
    ("кто помогает с венчурными инвестициями", "P9"),          # lexical — BM25 gets it
    ("к кому обратиться за деньгами для развития бизнеса", "P9"),  # PARAPHRASE — BM25 misses
]


def recall_at_k(store, k=3):
    hits = 0
    per = []
    for q, gold in GOLD:
        got = [c.ref_id for c, _ in store.retrieve_scored(q, k=k)]
        ok = gold in got
        hits += ok
        per.append((q[:40], gold, "HIT " if ok else "MISS", got[:3]))
    return hits / len(GOLD), per


def main():
    print("Loading fastembed multilingual embedder (first run downloads ~130MB ONNX)...")
    doc_embed, query_embed = make_embedder()
    bm = build_index(DOCS, chunk_tokens=60, overlap=8)
    hy = build_index(DOCS, chunk_tokens=60, overlap=8, embed_fns=(doc_embed, query_embed))
    for label, store in (("BM25-only", bm), ("HYBRID (BM25+dense RRF)", hy)):
        r, per = recall_at_k(store, k=3)
        print(f"\n=== {label}: recall@3 = {r:.2f} ===")
        for q, gold, res, got in per:
            print(f"  [{res}] gold={gold:3} q='{q}' -> {got}")
    print("\n  The paraphrase query ('за деньгами для бизнеса' vs 'венчурным инвестициям') is where")
    print("  dense recovers what BM25 misses — the hybrid quality lever, on real Russian.")


if __name__ == "__main__":
    main()
