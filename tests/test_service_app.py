import json
from fastapi.testclient import TestClient
from service.app import create_app
from service.rag import build_index


def _docs():
    return [
        {"text": "Митап по нетворкингу для резидентов в четверг.", "kind": "event",
         "ref_id": "E1", "domain_id": "D1", "title": "Митап"},
        {"text": "Эксперт по инвестициям помогает с раундами.", "kind": "post",
         "ref_id": "P9", "domain_id": "D2", "title": "Инвестиции"},
    ]


def _client():
    store = build_index(_docs())
    fake_stream = lambda prompt, max_tokens: iter(["Ответ ", "готов", "."])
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


def test_chat_error_event_when_generation_fails():
    store = build_index(_docs())
    def boom(prompt, max_tokens):
        raise RuntimeError("model down")
        yield  # pragma: no cover
    app = create_app(store=store, stream_fn=boom)
    r = TestClient(app).post("/chat", json={"question": "привет"})
    events = _parse_sse(r.text)
    assert any(e["event"] == "error" for e in events)   # caller (.NET) falls back
