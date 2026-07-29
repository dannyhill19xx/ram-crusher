from fastapi.testclient import TestClient

from integrations.legal.auth import Auth
from integrations.legal.store import LegalStore
from integrations.legal.webapp import create_legal_app


def _fake(system, context, question, max_tokens):
    yield ""


def test_auth_disabled_without_password():
    a = Auth(None)
    assert a.enabled is False and a.check_password("anything") is False


def test_token_roundtrip_tamper_and_expiry():
    a = Auth("pw", secret="s", ttl_seconds=100)
    t = a.issue(now=1000)
    assert a.valid(t, now=1050) is True
    assert a.valid(t, now=2000) is False                 # expired
    assert a.valid(t + "x", now=1050) is False            # tampered signature
    assert Auth("pw", secret="OTHER").valid(t, now=1050) is False  # wrong secret
    assert a.check_password("pw") and not a.check_password("nope")


def _client(tmp_path, password=None):
    app = create_legal_app(_fake, store=LegalStore(str(tmp_path / "l.db")),
                           upload_dir=str(tmp_path / "up"), password=password)
    return TestClient(app)


def test_unauthenticated_redirects_to_login(tmp_path):
    c = _client(tmp_path, password="pw")
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert c.get("/health").status_code == 200            # health stays open


def test_login_flow(tmp_path):
    c = _client(tmp_path, password="pw")
    assert c.post("/login", data={"password": "wrong"}, follow_redirects=False).status_code == 401
    ok = c.post("/login", data={"password": "pw"}, follow_redirects=False)
    assert ok.status_code == 303 and Auth.COOKIE in ok.cookies
    assert c.get("/").status_code == 200                  # cookie now lets us in (client keeps it)


def test_no_password_means_open(tmp_path):
    assert _client(tmp_path).get("/").status_code == 200  # demo/dev stays open
