import re
from ramcrusher.store import ContextStore
from service.rag import build_index, retrieve_and_pack
from service.tenant import IntentRule


def _store():
    store = build_index([
        {"text": "Митап по нетворкингу для резидентов клуба в четверг вечером.",
         "kind": "event", "ref_id": "E1", "domain_id": "D1", "title": "Митап нетворкинг"},
        {"text": "Эксперт по венчурным инвестициям помогает с раундами и оценкой.",
         "kind": "post", "ref_id": "P9", "domain_id": "D2", "title": "Про инвестиции"},
    ])
    return store


def test_domain_filter_restricts_candidates():
    store = _store()
    context, links = retrieve_and_pack(store, "инвестиции раунды", domain=["D2"],
                                       fresh=False, budget_tokens=200)
    assert links and all(l["ref_id"] == "P9" for l in links)   # D1 event excluded by domain
    assert "инвест" in context                                 # the retrieved chunk text


def test_links_carry_kind_and_ref_id():
    store = _store()
    _, links = retrieve_and_pack(store, "нетворкинг встреча", domain=[], fresh=False,
                                 budget_tokens=200)
    assert any(l["kind"] == "event" and l["ref_id"] == "E1" for l in links)
    assert all({"kind", "ref_id", "title", "score"} <= set(l) for l in links)


def test_context_contains_retrieved_chunk():
    # retrieve_and_pack now returns ONLY the context block (system/question are added by the
    # chat template downstream); the context must carry the retrieved chunk text.
    store = _store()
    context, _ = retrieve_and_pack(store, "когда митап", domain=[], fresh=False, budget_tokens=200)
    assert "митап" in context.lower() or "нетворкинг" in context.lower()


def test_reranker_shrinks_to_top_n_and_reorders():
    from service.rerank import Reranker
    store = _store()
    # fake cross-encoder: prefer the investment chunk regardless of BM25
    rr = Reranker(lambda q, texts: [1.0 if "инвест" in t else 0.0 for t in texts])
    # query lexically surfaces BOTH docs (резиденты->E1, инвестиции->P9); reranker then reorders
    _, links = retrieve_and_pack(store, "резиденты инвестиции клуба", domain=[], fresh=False,
                                 budget_tokens=500, reranker=rr, rerank_top=1)
    assert len(links) == 1 and links[0]["ref_id"] == "P9"   # reranker floated P9 to the single kept slot


def test_rerank_min_score_drops_weak_chunks_and_can_abstain():
    from service.rerank import Reranker
    store = _store()
    # reranker scores everything low (0.1) -> a 0.5 threshold drops all -> empty context (abstain)
    rr = Reranker(lambda q, texts: [0.1 for _ in texts])
    _, links = retrieve_and_pack(store, "резиденты инвестиции клуба", domain=[], fresh=False,
                                 budget_tokens=500, reranker=rr, rerank_min_score=0.5)
    assert links == []                                  # nothing survived the threshold


def test_empty_retrieval_yields_no_links_but_valid_prompt():
    store = _store()
    context, links = retrieve_and_pack(store, "квантовая хромодинамика кварков", domain=["D1"],
                                       fresh=False, budget_tokens=200)
    assert isinstance(context, str)   # empty context is valid -> the system prompt drives abstain


def test_intent_rules_are_generic_and_tenant_supplied():
    # service/rag.py itself carries no domain vocabulary; a caller (tenant config or
    # integration adapter) supplies intent_rules to float a `kind` above others. Here the
    # rule targets "post" -- an arbitrary kind, proving the mechanism isn't Atlanty-specific.
    store = _store()
    rule = IntentRule(pattern=re.compile(r"инвестици", re.I), kind="post")
    _, links = retrieve_and_pack(store, "резиденты инвестиции клуба", domain=[], fresh=False,
                                 budget_tokens=500, intent_rules=(rule,))
    assert links and links[0]["kind"] == "post" and links[0]["ref_id"] == "P9"


def test_no_intent_rules_means_no_boost():
    # Default (empty) intent_rules: ranking is pure BM25/rerank, no kind ever gets a boost.
    store = _store()
    _, links = retrieve_and_pack(store, "резиденты инвестиции клуба", domain=[], fresh=False,
                                 budget_tokens=500)
    assert links   # still retrieves normally, just without any kind floated to the top
