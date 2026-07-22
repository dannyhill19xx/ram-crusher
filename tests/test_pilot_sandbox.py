import json

from fastapi.testclient import TestClient

from scripts.pilot_sandbox import build_demo_app


def _write(tmp_path, rel, content):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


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


def test_build_demo_app_indexes_content_dir_and_registers_a_tenant(tmp_path):
    _write(tmp_path, "faq.md", "# Как вступить в клуб\n\nПодайте заявку на сайте.")
    app, api_key, n_chunks = build_demo_app(str(tmp_path), tenant_id="acme")
    assert n_chunks >= 1
    assert api_key   # auto-generated, non-empty

    r = TestClient(app).get("/health", headers={"Authorization": f"Bearer {api_key}"})
    assert r.status_code == 200 and r.json()["tenants"] == 1


def test_demo_mode_without_model_path_returns_retrieved_chunk_with_links(tmp_path):
    _write(tmp_path, "faq.md", "# Как вступить в клуб\n\nПодайте заявку на сайте клуба.")
    app, api_key, _ = build_demo_app(str(tmp_path), tenant_id="acme")
    client = TestClient(app)

    r = client.post("/chat", json={"question": "как вступить в клуб"},
                    headers={"Authorization": f"Bearer {api_key}"})
    assert r.status_code == 200
    events = _parse_sse(r.text)
    tokens = "".join(e["data"]["delta"] for e in events if e["event"] == "token")
    assert "demo mode" in tokens.lower()
    assert "заявку" in tokens.lower()
    done = [e for e in events if e["event"] == "done"][0]
    assert done["data"]["links"]   # citation still comes through in demo mode


def test_unknown_api_key_rejected_for_the_demo_tenant(tmp_path):
    _write(tmp_path, "faq.md", "# FAQ\n\ntext")
    app, api_key, _ = build_demo_app(str(tmp_path), tenant_id="acme")
    r = TestClient(app).post("/chat", json={"question": "faq"},
                             headers={"Authorization": "Bearer wrong-key"})
    assert r.status_code == 401


def test_custom_api_key_is_honored_when_given(tmp_path):
    _write(tmp_path, "faq.md", "# FAQ\n\ntext")
    app, api_key, _ = build_demo_app(str(tmp_path), tenant_id="acme", api_key="my-custom-key")
    assert api_key == "my-custom-key"
    r = TestClient(app).get("/health", headers={"Authorization": "Bearer my-custom-key"})
    assert r.status_code == 200
