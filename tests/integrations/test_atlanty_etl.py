from integrations.atlanty.etl import build_docs, PUBLIC_KINDS, PUBLIC_QUERIES
from integrations.atlanty.config import INTENT_RULES


def test_event_docs_carry_category_anchor_and_date():
    # Lexical gap: an event doc says "Митап по нетворкингу" but a user asks "какие мероприятия".
    # ETL must add a category anchor (мероприятие/событие) so lexical retrieval reaches it, and
    # carry the date for "когда" queries.
    from service.rag import build_index
    docs = build_docs({"events": [
        {"id": "E1", "title": "Митап по нетворкингу", "description": "встреча резидентов",
         "community_id": "D1", "status": "published", "start_at": "2026-08-01 19:00"}]})
    assert any("мероприят" in d["text"].lower() for d in docs)      # category anchor present
    assert any("2026-08-01" in d["text"] for d in docs)             # date carried
    store = build_index(docs, chunk_tokens=80, overlap=8)
    hits = store.retrieve_scored("какие ближайшие мероприятия клуба", k=1)
    assert hits and hits[0][0].ref_id == "E1"                       # flagship query now reaches it


def test_category_query_ranks_event_first_not_community():
    # Exact VM finding: an event titled "Летучка" has NO category word, while a community's
    # constitution mentions "мероприятия" — so "какие мероприятия" pulled the COMMUNITY and the
    # event abstained/ranked below. The ETL anchor makes the event reachable, and the event-intent
    # boost floats it to the top -> the flagship query returns the event first (no regress vs the
    # old rule-based GetUpcomingForGptAsync).
    from service.rag import build_index, retrieve_and_pack
    rows = {
        "departments": [{"id": "D1", "name": "КВК Нетворкинг",
                         "constitution": "Мы регулярно проводим встречи и мероприятия для роста."}],
        "events": [{"id": "E1", "title": "Летучка по продажам", "description": "разбор кейсов",
                    "community_id": "D1", "status": "published", "start_at": "2026-08-05 18:00"}],
    }
    store = build_index(build_docs(rows), chunk_tokens=80, overlap=8)
    _, links = retrieve_and_pack(store, "какие ближайшие мероприятия", domain=[],
                                 fresh=False, budget_tokens=300, intent_rules=INTENT_RULES)
    assert links and links[0]["kind"] == "event" and links[0]["ref_id"] == "E1"


def test_etl_queries_use_real_mp_core_api_table_names_and_status():
    # Regression for the VM smoke-test bugs: the mp-core-api schema uses table `post`
    # (singular, EF ToTable("post")) and stores Event.Status LOWERCASE ('published').
    posts = PUBLIC_QUERIES["posts"].lower()
    assert " from post " in f" {posts} " and "from posts" not in posts       # singular table
    assert "is_published = true" in posts                                    # app's canonical public gate
    assert "published_at is not null" not in posts                           # NOT the (buggy) timestamp gate
    comments = PUBLIC_QUERIES["comments"].lower()
    assert "join post " in comments and "join posts" not in comments          # singular in JOIN
    assert "p.is_published = true" in comments                                # comment inherits post's gate
    assert "'published'" in PUBLIC_QUERIES["events"]                           # lowercase enum value
    assert "'Published'" not in PUBLIC_QUERIES["events"]
    assert "from departments" in PUBLIC_QUERIES["departments"].lower()
    assert "from events" in PUBLIC_QUERIES["events"].lower()


def _rows():
    return {
        "departments": [
            {"id": "D1", "name": "КВК Маркетинг", "description": "Про маркетинг",
             "constitution": "Помогаем друг другу расти."}],
        "events": [
            {"id": "E1", "title": "Митап по нетворкингу", "description": "Встреча резидентов",
             "short_description": "нетворкинг", "community_id": "D1", "status": "Published"},
            {"id": "E2", "title": "Черновик", "description": "не готово",
             "community_id": "D1", "status": "Draft"}],          # unpublished -> excluded
        "posts": [
            {"id": "P1", "title": "Итоги встречи", "text": "Было здорово", "markdown": "",
             "community_id": "D1", "deleted_at": None, "is_published": True},
            {"id": "P2", "title": "Удалённый", "text": "спам",
             "community_id": "D1", "deleted_at": "2026-06-01", "is_published": True},  # soft-deleted -> excluded
            {"id": "P3", "title": "Черновик поста", "text": "ещё не опубликован",
             "community_id": "D1", "deleted_at": None, "is_published": False}],  # unpublished -> excluded (privacy)
        "comments": [
            {"id": "C1", "body": "Спасибо за организацию!", "post_id": "P1",
             "community_id": "D1", "deleted_at": None}],
    }


def test_etl_emits_only_public_content_with_metadata():
    docs = build_docs(_rows())
    ids = {(d["kind"], d["ref_id"]) for d in docs}
    assert ("community", "D1") in ids
    assert ("event", "E1") in ids
    assert ("post", "P1") in ids
    assert ("comment", "C1") in ids
    # excluded: unpublished event, deleted post, unpublished-but-not-deleted post
    assert ("event", "E2") not in ids
    assert ("post", "P2") not in ids
    assert ("post", "P3") not in ids           # is_published=False must never be indexed (privacy)
    # every kind is in the allow-list; every doc carries domain_id + non-empty text + title
    for d in docs:
        assert d["kind"] in PUBLIC_KINDS
        assert d["domain_id"] == "D1"
        assert d["text"].strip() and d["title"]


def test_etl_never_emits_private_or_sensitive_fields():
    rows = _rows()
    rows["messages"] = [{"id": "M1", "body": "приватное сообщение", "conversation_id": "X"}]
    rows["user_profiles"] = [{"id": "U1", "income_range": "10M+", "capital": "секрет"}]
    docs = build_docs(rows)
    blob = " ".join(d["text"] for d in docs)
    assert "приватное сообщение" not in blob      # private Message.Body never indexed
    assert "секрет" not in blob and "10M+" not in blob  # mask-gated profile fields never indexed
    assert all(d["kind"] != "message" and d["kind"] != "profile" for d in docs)
