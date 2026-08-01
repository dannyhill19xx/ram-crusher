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


# --- Defect 4: every mutating route must be gated, not a hand-maintained tuple of two ------------

def _viewer(tmp_path, **kw):
    users = {"viewer1": ("pw", "viewer"), "lawyer1": ("pw", "lawyer")}
    app = create_legal_app(_fake, store=LegalStore(str(tmp_path / "l.db")),
                           upload_dir=str(tmp_path / "up"), users=users, **kw)
    c = TestClient(app)
    c.post("/login", data={"username": "viewer1", "password": "pw"})
    return app, c


def _mutating_paths(app):
    """Every POST/PUT/PATCH/DELETE route the app declares, except the login form itself."""
    out = []
    for route in app.routes:
        methods = getattr(route, "methods", None) or set()
        if methods - {"GET", "HEAD", "OPTIONS"} and route.path != "/login":
            out.append((sorted(methods - {"GET", "HEAD", "OPTIONS"})[0], route.path))
    return sorted(out, key=lambda p: p[1])


def test_every_mutating_route_is_closed_to_a_viewer(tmp_path):
    """The list of write paths was `("/legal/analyze", "/legal/draft")` — an exact-membership tuple
    that three routes added later (`/legal/buffer/add`, `/legal/buffer/remove`,
    `/legal/buffer/clear`) were never added to, so a documented read-only `viewer` could add to,
    remove from and WIPE the shared team draft buffer. Enumerating the router instead of restating
    the list is the only version of this test that cannot be missed the next time a route lands."""
    app, c = _viewer(tmp_path, intake_root=str(tmp_path / "archive"))
    checked = []
    for method, path in _mutating_paths(app):
        url = path.replace("{doc_id}", "1")
        r = c.request(method, url, data={"doc_id": "x", "folder": str(tmp_path)},
                      follow_redirects=False)
        assert r.status_code == 403, f"{method} {path} is open to a viewer ({r.status_code})"
        checked.append(path)
    # the three routes the tuple missed must actually be among the ones just proven closed
    for missed in ("/legal/buffer/add", "/legal/buffer/remove", "/legal/buffer/clear"):
        assert missed in checked
    assert "/legal/seed" in checked, "the new archive-seeding route must be gated too"


def test_a_viewer_cannot_wipe_the_shared_draft_buffer(tmp_path):
    """Named explicitly because it is the worst of the three: the buffer is shared by the whole
    team, so one read-only account could destroy another lawyer's collected formulations."""
    app, c = _viewer(tmp_path)
    app.state.buffer.add({"doc_id": "d#p1", "title": "t", "page": 1, "clause_nums": [],
                          "text": "формулировка"})
    assert c.post("/legal/buffer/clear", follow_redirects=False).status_code == 403
    assert app.state.buffer.count() == 1


def test_a_writer_may_still_use_every_mutating_route(tmp_path):
    """A gate that refuses everyone is not access control."""
    app, c = _viewer(tmp_path, intake_root=str(tmp_path / "archive"))
    (tmp_path / "archive").mkdir()
    c.post("/login", data={"username": "lawyer1", "password": "pw"})
    for method, path in _mutating_paths(app):
        url = path.replace("{doc_id}", "1")
        r = c.request(method, url, data={"doc_id": "x", "folder": str(tmp_path / "archive")},
                      follow_redirects=False)
        assert r.status_code != 403, f"{method} {path} refuses a lawyer"


def test_read_routes_stay_open_to_a_viewer(tmp_path):
    """Gating by prefix (`/legal/buffer/`) would have caught the buffer writes and also swallowed
    `GET /legal/buffer/export`, a read. Gating by METHOD keeps reads open."""
    app, c = _viewer(tmp_path, intake_root=str(tmp_path / "archive"))
    app.state.buffer.add({"doc_id": "d#p1", "title": "t", "page": 1, "clause_nums": [],
                          "text": "формулировка"})
    for path in ("/", "/legal/documents", "/legal/buffer", "/legal/buffer/export",
                 "/legal/draft", "/legal/search?q=договор", "/legal/seed"):
        assert c.get(path).status_code == 200, f"{path} is closed to a viewer"
