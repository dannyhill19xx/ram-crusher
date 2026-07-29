"""Sovereign retrieval eval — measure our RAG retrieval quality (recall@3, MRR) on a realistic
mixed club corpus with HARD Russian queries (category, topic-in-community, paraphrase, temporal),
so 'raise to QuePasa's level' is measured, not asserted. Uses the real hybrid (BM25+dense) +
multilingual reranker + retrieve_and_pack pipeline.

Run: PYTHONIOENCODING=utf-8 python -m spike.atlanty_retrieval_eval
"""
from integrations.atlanty.etl import build_docs
from service.rag import build_index, retrieve_and_pack

CORPUS = {
    "departments": [
        {"id": "D1", "name": "КВК Маркетинг", "description": "Про маркетинг и продажи",
         "constitution": "Помогаем друг другу расти в маркетинге, делимся клиентами и кейсами."},
        {"id": "D2", "name": "КВК Финансы и инвестиции", "description": "Про деньги и капитал",
         "constitution": "Обсуждаем инвестиции, привлечение капитала и личные финансы."},
        {"id": "D3", "name": "КВК Нетворкинг", "description": "Про связи и знакомства",
         "constitution": "Развиваем полезные связи между резидентами клуба."},
    ],
    "events": [
        {"id": "E1", "title": "Митап по нетворкингу", "description": "встреча резидентов",
         "community_id": "D3", "status": "published", "start_at": "2026-08-01 19:00"},
        {"id": "E2", "title": "Летучка по продажам", "description": "разбор кейсов и практик",
         "community_id": "D1", "status": "published", "start_at": "2026-08-05 18:00"},
        {"id": "E3", "title": "Мастер-класс по венчурным раундам", "description": "как готовить раунд",
         "community_id": "D2", "status": "published", "start_at": "2026-08-10 18:00"},
    ],
    # is_published is REQUIRED as of the fail-closed public gate (integrations/atlanty/etl.py,
    # merged 2026-07-29 in PR #3): the canonical gate is `is_published is True`, not
    # `published_at IS NOT NULL`. Without the flag these two posts were silently dropped from the
    # index, shrinking this eval's corpus from 8 docs to 6 and its BM25 recall@3 from 0.90 to 0.70
    # — a stale fixture masquerading as a quality regression. Caught by `python -m bench run
    # --suites retrieval` (VERDICT: FAILED), which is why that gate must run after every merge.
    "posts": [
        {"id": "P1", "title": "Итоги встречи маркетологов", "text": "обсудили планы и поблагодарили",
         "community_id": "D1", "deleted_at": None, "published_at": "2026-07-20",
         "is_published": True},
        {"id": "P2", "title": "Как привлечь инвестора в стартап", "text": "советы по деньгам и фондам",
         "community_id": "D2", "deleted_at": None, "published_at": "2026-07-22",
         "is_published": True},
    ],
    "comments": [],
}

# gold = set of acceptable ref_ids; a query is a hit if any gold appears in the top-k.
GOLD = [
    ("какие ближайшие мероприятия клуба", {"E1", "E2", "E3"}),        # category
    ("куда сходить на этой неделе", {"E1", "E2", "E3"}),              # paraphrase temporal
    ("мероприятия про финансы и инвестиции", {"E3"}),                # topic-in-community (needs КВК name)
    ("расскажи про сообщество маркетинга", {"D1"}),                  # community
    ("когда митап по нетворкингу", {"E1"}),                          # specific
    ("как найти инвестора для стартапа", {"P2"}),                    # paraphrase topic
    # harder, more semantic (less lexical overlap) — headroom to measure the embedder:
    ("где в клубе обсуждают деньги и капитал", {"D2", "P2", "E3"}),   # finance topic, no "финансы"
    ("мастер-класс про инвестиции", {"E3"}),                         # venture rounds == investments
    ("клуб для развития полезных связей", {"D3"}),                    # netcorking community, paraphrase
    ("что нового у маркетологов", {"P1", "D1"}),                      # marketing news
]


def _order(store, q, reranker):
    _, links = retrieve_and_pack(store, q, domain=[], fresh=False, budget_tokens=400,
                                 reranker=reranker, retrieve_k=20, rerank_top=5)
    return [l["ref_id"] for l in links]


def _score(store, reranker):
    hits3 = mrr = 0.0
    rows = []
    for q, gold in GOLD:
        order = _order(store, q, reranker)
        top3 = order[:3]
        rank = next((i + 1 for i, r in enumerate(order) if r in gold), 0)
        hits3 += 1 if (gold & set(top3)) else 0
        mrr += (1.0 / rank) if rank else 0.0
        rows.append((q, top3, bool(gold & set(top3)), (1.0 / rank if rank else 0.0)))
    n = len(GOLD)
    return hits3 / n, mrr / n, rows


def main():
    de = qe = rr = None
    try:
        from service.embed import make_embedder
        de, qe = make_embedder()
    except Exception as ex:
        print(f"  (no embedder: {ex})")
    try:
        from service.rerank import make_reranker
        rr = make_reranker()
    except Exception as ex:
        print(f"  (no reranker: {ex})")

    docs = build_docs(CORPUS)
    s_bm = build_index(docs, chunk_tokens=120, overlap=16)
    s_hy = build_index(docs, chunk_tokens=120, overlap=16, embed_fns=((de, qe) if de else None))

    configs = [("BM25-only", s_bm, None), ("hybrid (DEFAULT)", s_hy, None)]
    if rr:
        configs.append(("hybrid + reranker", s_hy, rr))
    print(f"  {'config':22}{'recall@3':>10}{'MRR':>8}")
    best = None
    for name, store, reranker in configs:
        r3, mrr, rows = _score(store, reranker)
        print(f"  {name:22}{r3:>10.2f}{mrr:>8.2f}")
        if name == "hybrid (DEFAULT)":
            best = rows
    print("\n  per-query (hybrid, DEFAULT config):")
    print(f"  {'query':44}{'top-3':22}{'hit@3':>6}{'1/rank':>8}")
    for q, top3, hit, rr_ in best:
        print(f"  {q[:43]:44}{str(top3):22}{('✓' if hit else '✗'):>6}{rr_:>8.2f}")
    print("\n  READ: the off-the-shelf multilingual reranker HURTS Russian (demotes correct hits);")
    print("  hybrid BM25+dense is the sovereign default. A validated RU reranker (bge-reranker-v2-m3)")
    print("  is the next lever toward QuePasa's fine-tuned-reranker quality.")


if __name__ == "__main__":
    main()
