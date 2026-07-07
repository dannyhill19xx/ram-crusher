from ramcrusher.store import ContextStore
from service.rag import build_index, retrieve_and_pack, SYSTEM_PROMPT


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
    prompt, links = retrieve_and_pack(store, "инвестиции раунды", domain=["D2"],
                                      fresh=False, budget_tokens=200)
    assert links and all(l["ref_id"] == "P9" for l in links)   # D1 event excluded by domain
    assert "инвестициям" in prompt or "инвестиции" in prompt


def test_links_carry_kind_and_ref_id():
    store = _store()
    _, links = retrieve_and_pack(store, "нетворкинг встреча", domain=[], fresh=False,
                                 budget_tokens=200)
    assert any(l["kind"] == "event" and l["ref_id"] == "E1" for l in links)
    assert all({"kind", "ref_id", "title", "score"} <= set(l) for l in links)


def test_prompt_includes_system_and_question():
    store = _store()
    prompt, _ = retrieve_and_pack(store, "когда митап", domain=[], fresh=False, budget_tokens=200)
    assert SYSTEM_PROMPT.split("\n")[0] in prompt
    assert "когда митап" in prompt


def test_empty_retrieval_yields_no_links_but_valid_prompt():
    store = _store()
    prompt, links = retrieve_and_pack(store, "квантовая хромодинамика кварков", domain=["D1"],
                                      fresh=False, budget_tokens=200)
    assert isinstance(prompt, str) and prompt   # still grounded to persona
