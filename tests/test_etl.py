from service.etl import build_docs, PUBLIC_KINDS, PUBLIC_QUERIES


def test_etl_queries_use_real_mp_core_api_table_names_and_status():
    # Regression for the VM smoke-test bugs: the mp-core-api schema uses table `post`
    # (singular, EF ToTable("post")) and stores Event.Status LOWERCASE ('published').
    posts = PUBLIC_QUERIES["posts"].lower()
    assert " from post " in f" {posts} " and "from posts" not in posts       # singular table
    comments = PUBLIC_QUERIES["comments"].lower()
    assert "join post " in comments and "join posts" not in comments          # singular in JOIN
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
             "community_id": "D1", "deleted_at": None, "published_at": "2026-07-01"},
            {"id": "P2", "title": "Удалённый", "text": "спам",
             "community_id": "D1", "deleted_at": "2026-06-01"}],  # soft-deleted -> excluded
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
    # excluded: unpublished event, deleted post
    assert ("event", "E2") not in ids
    assert ("post", "P2") not in ids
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
