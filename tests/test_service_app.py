import json
from fastapi.testclient import TestClient
from service.app import create_app
from service.config import RagConfig
from service.rag import build_index
from service.cache import SemanticCache
from service.tenant import Tenant, TenantRegistry

_VOCAB = ["митап", "спикер", "инвестиции", "когда", "клуб"]
def _emb(t):
    return [float(t.lower().count(w)) for w in _VOCAB]


def _docs():
    return [
        {"text": "Митап по нетворкингу для резидентов в четверг.", "kind": "event",
         "ref_id": "E1", "domain_id": "D1", "title": "Митап"},
        {"text": "Эксперт по инвестициям помогает с раундами.", "kind": "post",
         "ref_id": "P9", "domain_id": "D2", "title": "Инвестиции"},
    ]


def _client():
    store = build_index(_docs())
    fake_stream = lambda system, context, question, max_tokens: iter(["Ответ ", "готов", "."])
    app = create_app(store=store, stream_fn=fake_stream)
    return TestClient(app)


def _parse_sse(text):
    events, ev = [], {}
    for line in text.splitlines():
        if line.startswith("event:"):
            ev["event"] = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            ev["data"] = json.loads(line.split(":", 1)[1].strip())
        elif line == "" and ev:
            events.append(ev); ev = {}
    if ev:
        events.append(ev)
    return events


def test_health_reports_index_loaded():
    r = _client().get("/health")
    assert r.status_code == 200
    assert r.json()["chunks"] >= 1 and r.json()["status"] == "ok"


def test_chat_streams_tokens_then_done_with_links():
    r = _client().post("/chat", json={"question": "когда митап", "domain": ["D1"], "fresh": False})
    assert r.status_code == 200
    events = _parse_sse(r.text)
    tokens = [e["data"]["delta"] for e in events if e["event"] == "token"]
    done = [e for e in events if e["event"] == "done"]
    assert "".join(tokens) == "Ответ готов."
    assert len(done) == 1
    assert all(l["ref_id"] == "E1" for l in done[0]["data"]["links"])   # domain=D1 -> only E1


def test_cache_hit_short_circuits_without_calling_model():
    store = build_index(_docs())
    def boom(system, context, question, max_tokens):
        raise AssertionError("model must NOT be called on a cache hit")
        yield  # pragma: no cover
    cache = SemanticCache(_emb, threshold=0.9)
    cache.put("когда митап и кто спикер", "Готовый ответ.", [{"kind": "event", "ref_id": "E1"}])
    app = create_app(store=store, stream_fn=boom, cache=cache)
    events = _parse_sse(TestClient(app).post("/chat", json={"question": "когда митап спикер"}).text)
    done = [e for e in events if e["event"] == "done"]
    assert done and done[0]["data"]["cached"] is True
    assert "Готовый ответ." in "".join(e["data"]["delta"] for e in events if e["event"] == "token")


def test_cache_miss_then_populates():
    store = build_index(_docs())
    fake = lambda s, c, q, m: iter(["Ответ ", "из ", "модели."])
    cache = SemanticCache(_emb, threshold=0.9)
    client = TestClient(create_app(store=store, stream_fn=fake, cache=cache))
    events = _parse_sse(client.post("/chat", json={"question": "когда митап и кто спикер",
                                                   "domain": ["D1"]}).text)
    assert any(e["event"] == "done" and e["data"]["cached"] is False for e in events)
    hit = cache.get("когда митап спикер", scope="D1")   # cached under the D1 scope
    assert hit is not None and "из" in hit[0]


def test_chat_error_event_when_generation_fails():
    store = build_index(_docs())
    def boom(system, context, question, max_tokens):
        raise RuntimeError("model down")
        yield  # pragma: no cover
    app = create_app(store=store, stream_fn=boom)
    r = TestClient(app).post("/chat", json={"question": "привет"})
    events = _parse_sse(r.text)
    assert any(e["event"] == "error" for e in events)   # caller (.NET) falls back


def _auth_app():
    store = build_index(_docs())
    fake_stream = lambda system, context, question, max_tokens: iter(["ok"])
    cfg = RagConfig(api_key="secret123")
    return create_app(store=store, stream_fn=fake_stream, cfg=cfg)


def test_health_never_requires_auth():
    r = TestClient(_auth_app()).get("/health")
    assert r.status_code == 200


def test_chat_rejects_missing_or_wrong_bearer_token_when_api_key_set():
    client = TestClient(_auth_app())
    r = client.post("/chat", json={"question": "когда митап"})
    assert r.status_code == 401

    r = client.post("/chat", json={"question": "когда митап"},
                    headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401


def test_chat_accepts_correct_bearer_token():
    client = TestClient(_auth_app())
    r = client.post("/chat", json={"question": "когда митап"},
                    headers={"Authorization": "Bearer secret123"})
    assert r.status_code == 200


def test_reindex_also_requires_auth_when_api_key_set():
    client = TestClient(_auth_app())
    assert client.post("/reindex").status_code == 401
    r = client.post("/reindex", headers={"Authorization": "Bearer secret123"})
    assert r.status_code == 200


def test_auth_disabled_by_default_when_no_api_key_configured():
    # RagConfig() default (api_key="") -- matches every pre-existing test in this file
    store = build_index(_docs())
    fake_stream = lambda system, context, question, max_tokens: iter(["ok"])
    app = create_app(store=store, stream_fn=fake_stream, cfg=RagConfig())
    r = TestClient(app).post("/chat", json={"question": "когда митап"})
    assert r.status_code == 200          # no Authorization header needed


def test_rate_limit_rejects_excess_requests_per_window():
    store = build_index(_docs())
    fake_stream = lambda system, context, question, max_tokens: iter(["ok"])
    cfg = RagConfig(rate_limit_per_min=2)
    client = TestClient(create_app(store=store, stream_fn=fake_stream, cfg=cfg))
    codes = [client.post("/chat", json={"question": "когда митап"}).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429]      # 3rd request in the same minute is rejected


def test_status_never_requires_auth_and_starts_at_zero():
    app = create_app(store=build_index(_docs()), stream_fn=lambda s, c, q, m: iter(["ok"]),
                     cfg=RagConfig(api_key="secret123"))
    r = TestClient(app).get("/status")
    assert r.status_code == 200
    body = r.json()
    assert body["total_requests"] == 0 and body["errors"] == 0
    assert body["cache_hit_rate"] is None and body["avg_latency_s"] is None


def test_status_counts_chat_requests_cache_hits_and_errors():
    store = build_index(_docs())
    fake_stream = lambda s, c, q, m: iter(["Ответ."])
    cache = SemanticCache(_emb, threshold=0.9)
    cache.put("когда митап и кто спикер", "Готовый ответ.", [])
    app = create_app(store=store, stream_fn=fake_stream, cache=cache)
    client = TestClient(app)

    client.post("/chat", json={"question": "когда митап спикер"})   # cache hit
    client.post("/chat", json={"question": "что-то другое про клуб"})  # miss -> generates

    def boom(s, c, q, m):
        raise RuntimeError("down")
        yield  # pragma: no cover
    app2 = create_app(store=store, stream_fn=boom)
    TestClient(app2).post("/chat", json={"question": "привет"})     # error

    s1 = client.get("/status").json()
    assert s1["total_requests"] == 2 and s1["cache_hits"] == 1
    assert s1["cache_hit_rate"] == 0.5 and s1["errors"] == 0

    s2 = TestClient(app2).get("/status").json()
    assert s2["errors"] == 1


def test_dashboard_renders_html_with_status_values():
    app = create_app(store=build_index(_docs()), stream_fn=lambda s, c, q, m: iter(["ok"]))
    r = TestClient(app).get("/dashboard")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Status" in r.text and "Total requests" in r.text


def _multi_tenant_client():
    tenants = TenantRegistry()
    tenants.register("key-a", Tenant(tenant_id="a", store=build_index([
        {"text": "Митап по нетворкингу для резидентов в четверг.", "kind": "event",
         "ref_id": "E1", "domain_id": "D1", "title": "Митап"}])))
    tenants.register("key-b", Tenant(tenant_id="b", store=build_index([
        {"text": "Эксперт по инвестициям помогает с раундами.", "kind": "post",
         "ref_id": "P9", "domain_id": "D2", "title": "Инвестиции"}])))
    fake_stream = lambda system, context, question, max_tokens: iter(["ok"])
    app = create_app(stream_fn=fake_stream, tenants=tenants)
    return TestClient(app), tenants


def test_unknown_api_key_rejected_in_multi_tenant_mode():
    client, _ = _multi_tenant_client()
    r = client.post("/chat", json={"question": "когда митап"},
                    headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_missing_bearer_rejected_in_multi_tenant_mode():
    client, _ = _multi_tenant_client()
    assert client.post("/chat", json={"question": "когда митап"}).status_code == 401


def test_chat_isolated_per_tenant_no_cross_tenant_leakage():
    client, _ = _multi_tenant_client()
    ra = client.post("/chat", json={"question": "когда митап"},
                      headers={"Authorization": "Bearer key-a"})
    rb = client.post("/chat", json={"question": "инвестиции раунды"},
                      headers={"Authorization": "Bearer key-b"})
    links_a = [e for e in _parse_sse(ra.text) if e["event"] == "done"][0]["data"]["links"]
    links_b = [e for e in _parse_sse(rb.text) if e["event"] == "done"][0]["data"]["links"]
    assert links_a and all(l["ref_id"] == "E1" for l in links_a)
    assert links_b and all(l["ref_id"] == "P9" for l in links_b)


def test_documents_endpoint_ingests_into_callers_own_tenant_only():
    client, tenants = _multi_tenant_client()
    before_b = len(tenants.resolve("key-b").store)
    r = client.post("/documents", json={"documents": [
        {"text": "Новый пост про партнёрку.", "kind": "post", "ref_id": "P42",
         "domain_id": "D1", "title": "Партнёрка"}]},
        headers={"Authorization": "Bearer key-a"})
    assert r.status_code == 200
    assert tenants.resolve("key-a").store.retrieve_scored("партнёрка", k=1)
    assert len(tenants.resolve("key-b").store) == before_b   # tenant B's index untouched


def test_documents_endpoint_requires_auth_in_multi_tenant_mode():
    client, _ = _multi_tenant_client()
    r = client.post("/documents", json={"documents": [{"text": "x"}]})
    assert r.status_code == 401


def test_health_reports_tenant_count_in_multi_tenant_mode():
    client, _ = _multi_tenant_client()
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["tenants"] == 2


def test_health_reports_no_tenant_count_in_single_tenant_mode():
    r = _client().get("/health")
    assert r.json()["tenants"] is None
