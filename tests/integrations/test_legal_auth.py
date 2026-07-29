from fastapi.testclient import TestClient

from integrations.legal.auth import Auth, parse_users
from integrations.legal.store import LegalStore
from integrations.legal.webapp import create_legal_app


def _fake(system, context, question, max_tokens):
    yield ""


def test_parse_users_and_default_role():
    u = parse_users("alice:pw:lawyer,bob:pw2:viewer,carol:pw3")
    assert u["alice"] == ("pw", "lawyer") and u["bob"] == ("pw2", "viewer")
    assert u["carol"] == ("pw3", "lawyer")            # role defaults to lawyer


def test_check_and_token_claims():
    a = Auth({"alice": ("pw", "lawyer")}, secret="s", ttl_seconds=100)
    assert a.check("alice", "pw") == "lawyer"
    assert a.check("alice", "x") is None and a.check("ghost", "pw") is None
    t = a.issue("alice", "lawyer", now=1000)
    assert a.claims(t, now=1050) == {"user": "alice", "role": "lawyer"}
    assert a.claims(t, now=2000) is None              # expired
    assert a.claims(t + "x", now=1050) is None        # tampered
    assert Auth({"alice": ("pw", "lawyer")}, secret="OTHER").claims(t, now=1050) is None
    assert Auth().enabled is False                    # no users -> open


def _client(tmp_path, users=None, password=None):
    app = create_legal_app(_fake, store=LegalStore(str(tmp_path / "l.db")),
                           upload_dir=str(tmp_path / "up"), users=users, password=password)
    return TestClient(app)


def test_unauthenticated_redirects_and_health_open(tmp_path):
    c = _client(tmp_path, password="pw")
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert c.get("/health").status_code == 200


def test_single_password_login(tmp_path):
    c = _client(tmp_path, password="pw")
    assert c.post("/login", data={"username": "user", "password": "no"}, follow_redirects=False).status_code == 401
    ok = c.post("/login", data={"username": "user", "password": "pw"}, follow_redirects=False)
    assert ok.status_code == 303 and Auth.COOKIE in ok.cookies
    assert c.get("/").status_code == 200


def test_viewer_role_cannot_write_lawyer_can(tmp_path):
    users = {"viewer1": ("pw", "viewer"), "lawyer1": ("pw", "lawyer")}
    c = _client(tmp_path, users=users)
    c.post("/login", data={"username": "viewer1", "password": "pw"})
    assert c.get("/").status_code == 200                                 # viewer can view
    assert c.post("/legal/analyze", files={"file": ("x.txt", b"text", "text/plain")},
                  follow_redirects=False).status_code == 403             # but not upload
    c.post("/login", data={"username": "lawyer1", "password": "pw"})     # switch to lawyer
    r = c.post("/legal/analyze", files={"file": ("d.txt", "договор".encode(), "text/plain")})
    assert r.status_code == 200                                          # lawyer may upload


def test_no_users_means_open(tmp_path):
    assert _client(tmp_path).get("/").status_code == 200
