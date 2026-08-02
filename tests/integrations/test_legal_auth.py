import ast
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from integrations.legal.auth import (ANONYMOUS_ENV, Auth, parse_users, require_access_control,
                                     resolve_secret)
from integrations.legal.store import LegalStore
from integrations.legal.webapp import create_legal_app

REPO = Path(__file__).resolve().parents[2]
DEPLOY = REPO / "deploy" / "legal"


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


# --- Defect 1: the cookie key was printed in the source, and the shipped deployment had no login --
#
# Reproduced 2026-08-01 on this branch: with LEGAL_PASSWORD set and LEGAL_SECRET unset,
#   Auth({}, secret=None).issue("mallory", "admin")
# minted a cookie that got 200 on `/?q=залог` with the archive text rendered, and 303 (accepted)
# on POST /legal/analyze. No password involved — only the constant "legal-appliance-secret" that
# anyone reading the public source could type. Compounding it, everything shipped in deploy/legal/
# pointed at LEGAL_USERS= empty, i.e. no login at all on 0.0.0.0:8000.

OLD_HARDCODED_SECRET = "legal-appliance-secret"


def test_the_source_code_constant_is_gone(monkeypatch):
    """Grepping the module is the only test that cannot be satisfied by moving the constant."""
    src = (REPO / "integrations" / "legal" / "auth.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    literals = [n.value for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert OLD_HARDCODED_SECRET not in literals, "a shared default cookie key is still in the source"


def test_a_cookie_forged_with_the_old_constant_is_refused(tmp_path, monkeypatch):
    """The exact reproduction, inverted: the forged admin session must not reach the archive."""
    monkeypatch.delenv("LEGAL_SECRET", raising=False)
    c = _client(tmp_path, password="correct-horse")
    for forger in (Auth({}, secret=None), Auth({}, secret=OLD_HARDCODED_SECRET)):
        c.cookies.set(Auth.COOKIE, forger.issue("mallory", "admin"))
        read = c.get("/?q=залог", follow_redirects=False)
        assert read.status_code == 303 and read.headers["location"] == "/login"
        assert "залог" not in read.text                       # no archive content leaks with it
        # the write path answered 303 before too — but as "upload accepted", so assert WHERE it goes
        write = c.post("/legal/analyze", files={"file": ("d.txt", b"x", "text/plain")},
                       follow_redirects=False)
        assert write.status_code == 303 and write.headers["location"] == "/login"
        c.cookies.clear()


def test_two_processes_without_a_configured_secret_do_not_share_a_key(monkeypatch):
    """With LEGAL_SECRET unset each Auth gets its own random key, so a token minted anywhere else
    — including in an attacker's copy of this source — verifies nowhere."""
    monkeypatch.delenv("LEGAL_SECRET", raising=False)
    a, b = Auth({"u": ("pw", "lawyer")}), Auth({"u": ("pw", "lawyer")})
    assert a.secret != b.secret and len(a.secret) >= 32
    assert b.claims(a.issue("u", "lawyer", now=1000), now=1050) is None


def test_a_configured_secret_still_survives_a_restart(monkeypatch):
    """The escape from per-process randomness is the documented one: set LEGAL_SECRET."""
    monkeypatch.setenv("LEGAL_SECRET", "a-real-deployment-secret")
    a, b = Auth({"u": ("pw", "lawyer")}), Auth({"u": ("pw", "lawyer")})
    assert b.claims(a.issue("u", "lawyer", now=1000), now=1050) == {"user": "u", "role": "lawyer"}


def test_a_missing_secret_is_announced_loudly(monkeypatch, capsys):
    """Random-per-process is safe but visible: sessions drop on restart, and the operator has to be
    told why rather than filing a ghost bug."""
    monkeypatch.delenv("LEGAL_SECRET", raising=False)
    Auth({"u": ("pw", "lawyer")})
    err = capsys.readouterr().err
    assert "LEGAL_SECRET" in err and "restart" in err.lower()


def test_no_announcement_when_there_is_nothing_to_protect(monkeypatch, capsys):
    """No users configured -> the cookie gates nothing; a warning there is noise that trains people
    to ignore the real one."""
    monkeypatch.delenv("LEGAL_SECRET", raising=False)
    Auth()
    assert "LEGAL_SECRET" not in capsys.readouterr().err


def test_resolve_secret_prefers_the_explicit_value_then_the_environment(monkeypatch):
    monkeypatch.setenv("LEGAL_SECRET", "from-env")
    assert resolve_secret("explicit") == b"explicit"
    assert resolve_secret(None) == b"from-env"
    monkeypatch.setenv("LEGAL_SECRET", "   ")                 # whitespace is not a secret
    assert resolve_secret(None) not in (b"", b"   ")


# --- Defect 1b: the shipped default must not be an open archive ---------------------------------

def test_the_appliance_refuses_to_serve_with_no_login_configured(monkeypatch):
    monkeypatch.delenv(ANONYMOUS_ENV, raising=False)
    with pytest.raises(RuntimeError) as ex:
        require_access_control(None, None)
    msg = str(ex.value)
    assert "LEGAL_USERS" in msg and "LEGAL_PASSWORD" in msg and ANONYMOUS_ENV in msg


def test_configured_credentials_satisfy_the_gate(monkeypatch):
    monkeypatch.delenv(ANONYMOUS_ENV, raising=False)
    assert require_access_control({"a": ("pw", "lawyer")}, None) == "authenticated"
    assert require_access_control(None, "pw") == "authenticated"


def test_an_explicit_opt_out_lets_a_single_user_pilot_run_open(monkeypatch, capsys):
    """A genuine air-gapped single-user pilot may legitimately want no login. It has to be asked
    for by name, and it has to be loud in the log."""
    monkeypatch.setenv(ANONYMOUS_ENV, "1")
    assert require_access_control(None, None) == "anonymous"
    err = capsys.readouterr().err
    assert ANONYMOUS_ENV in err and "WITHOUT a login" in err


def test_the_opt_out_is_not_triggered_by_an_empty_or_accidental_value(monkeypatch):
    for raw in ("", "  ", "0", "false", "no"):
        monkeypatch.setenv(ANONYMOUS_ENV, raw)
        with pytest.raises(RuntimeError):
            require_access_control(None, None)


# --- Defect 1c: the documented deployment path -------------------------------------------------

def _env_example():
    out = {}
    for line in (DEPLOY / ".env.example").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def test_the_documented_deployment_path_does_not_yield_an_open_archive(tmp_path, monkeypatch):
    """Following deploy/legal/README.md verbatim used to publish the whole archive on
    0.0.0.0:8000 with no login. Now the same path either refuses to start or asks for one."""
    monkeypatch.delenv(ANONYMOUS_ENV, raising=False)
    env = _env_example()
    users = parse_users(env.get("LEGAL_USERS"))
    password = env.get("LEGAL_PASSWORD") or None
    if not (users or password):
        with pytest.raises(RuntimeError) as ex:
            require_access_control(users or None, password,
                                   allow_anonymous=env.get(ANONYMOUS_ENV, ""))
        assert "LEGAL_USERS" in str(ex.value)
    else:                                              # or it ships credentials -> must be closed
        app = create_legal_app(_fake, store=LegalStore(str(tmp_path / "l.db")),
                               upload_dir=str(tmp_path / "up"), users=users or None,
                               password=password)
        assert TestClient(app).get("/", follow_redirects=False).status_code == 303


def test_filling_in_the_credentials_the_example_documents_gives_a_protected_instance(tmp_path):
    c = _client(tmp_path, users=parse_users("ivanov:s3cret:lawyer,petrova:pass:viewer"))
    assert c.get("/", follow_redirects=False).headers["location"] == "/login"
    assert c.post("/login", data={"username": "ivanov", "password": "s3cret"},
                  follow_redirects=False).status_code == 303
    assert c.get("/").status_code == 200


def test_the_env_example_names_the_opt_out_and_does_not_pre_enable_it():
    text = (DEPLOY / ".env.example").read_text(encoding="utf-8")
    assert ANONYMOUS_ENV in text, "the deliberate escape hatch must be visible where it is chosen"
    assert not _env_example().get(ANONYMOUS_ENV), "the example must not ship anonymous access on"


def test_compose_passes_the_opt_out_through_and_defaults_it_off():
    text = (DEPLOY / "compose.yaml").read_text(encoding="utf-8")
    assert ANONYMOUS_ENV in text, "the opt-out is unreachable from the shipped compose file"
    m = re.search(rf'{ANONYMOUS_ENV}:\s*"\$\{{{ANONYMOUS_ENV}:-([^}}]*)\}}"', text)
    assert m and m.group(1).strip() == "", f"compose defaults the opt-out to {m and m.group(1)!r}"


def test_the_readme_security_section_states_the_actual_requirement():
    """The section sold in the commercial proposal as «разграничение прав доступа» did not mention
    authentication at all, while the deploy recipe above it left it off."""
    text = (DEPLOY / "README.md").read_text(encoding="utf-8")
    section = text.split("## Security / compliance", 1)
    assert len(section) == 2, "the security section is gone"
    body = section[1].split("\n## ", 1)[0]
    for token in ("LEGAL_USERS", "LEGAL_SECRET", ANONYMOUS_ENV):
        assert token in body, f"the security section never mentions {token}"


def test_the_one_command_deploy_sets_credentials():
    text = (DEPLOY / "README.md").read_text(encoding="utf-8")
    recipe = text.split("## One-command deploy", 1)[1].split("\n## ", 1)[0]
    assert "LEGAL_USERS" in recipe, "the copy-paste deploy recipe still never configures a login"


def test_the_production_entry_point_refuses_an_accidentally_open_appliance():
    """webapp_entry.py loads a 4.7 GB model at import time, so the wiring is asserted on its
    source, the same way the abstain-floor wiring is."""
    src = (REPO / "integrations" / "legal" / "webapp_entry.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    called = [n for n in ast.walk(tree)
              if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "require_access_control"]
    assert called, "the production entry point never checks that a login is configured"
    create = next(n.lineno for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "create_legal_app")
    assert called[0].lineno < create, "the check must happen before the app (and model) is built"
