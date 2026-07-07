"""Russian retrieval eval (client note: quality was measured in English; re-measure on RU).
Small in-house needle set over sample club content; reports recall@k of the gold ref_id.
Run: PYTHONIOENCODING=utf-8 python -m spike.atlanty_rag_eval"""
from service.rag import build_index

GOLD = [
    {"q": "кто эксперт по венчурным инвестициям", "gold": "P9"},
    {"q": "когда митап по нетворкингу", "gold": "E1"},
    {"q": "правила и ценности сообщества маркетинга", "gold": "D1"},
    {"q": "итоги прошедшей встречи резидентов", "gold": "P1"},
]
DOCS = [
    {"text": "КВК Маркетинг: помогаем друг другу расти, делимся клиентами и опытом.",
     "kind": "community", "ref_id": "D1", "domain_id": "D1", "title": "КВК Маркетинг"},
    {"text": "Митап по нетворкингу для резидентов в четверг вечером в Москве.",
     "kind": "event", "ref_id": "E1", "domain_id": "D1", "title": "Митап"},
    {"text": "Эксперт по венчурным инвестициям помогает резидентам с раундами и оценкой.",
     "kind": "post", "ref_id": "P9", "domain_id": "D2", "title": "Инвестиции"},
    {"text": "Итоги прошедшей встречи: обсудили планы и поблагодарили организаторов.",
     "kind": "post", "ref_id": "P1", "domain_id": "D1", "title": "Итоги встречи"},
]


def recall_at_k(results, k):
    hits = sum(1 for r in results if r["gold"] in r["retrieved"][:k])
    return hits / len(results) if results else 0.0


def main():
    store = build_index(DOCS, chunk_tokens=60, overlap=8)
    results = []
    for item in GOLD:
        scored = store.retrieve_scored(item["q"], k=3)
        results.append({"gold": item["gold"], "retrieved": [c.ref_id for c, _ in scored]})
    for kk in (1, 3):
        print(f"  recall@{kk} = {recall_at_k(results, kk):.2f} (n={len(GOLD)})")
    print("  (Russian retrieval sanity on the Cyrillic-fixed + stemmed BM25; expand GOLD with real club data.)")


if __name__ == "__main__":
    main()
