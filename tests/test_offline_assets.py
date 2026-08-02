"""The appliance must make zero outbound requests. Verified against the SERVED html, not the
mockups: docs/legal/mockups/*.html are Stitch output and deliberately keep their CDN links."""
import re

from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app

EXTERNAL = re.compile(r"""["'(]\s*(?:https?:)?//(?!127\.0\.0\.1|localhost)""", re.I)


def _client():
    return TestClient(create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"])))


def test_home_page_has_no_external_references():
    html = _client().get("/").text
    found = EXTERNAL.findall(html)
    assert not found, f"served HTML reaches outside the contour: {found[:5]}"


def test_css_is_served_locally():
    r = _client().get("/assets/app.css")
    assert r.status_code == 200
    assert "text/css" in r.headers["content-type"]


def test_stylesheet_itself_has_no_external_imports():
    css = _client().get("/assets/app.css").text
    assert "@import" not in css
    assert "fonts.googleapis.com" not in css


def test_no_avatar_image_is_requested():
    """The generated stock portrait in the mockup was an outbound call on every page load."""
    assert "googleusercontent" not in _client().get("/").text


def test_a_dotdot_path_never_reaches_the_handler():
    """Documents the outer layer: httpx and Starlette normalize `..` before routing, so this
    payload 404s at the router. Kept so nobody mistakes it for proof that OUR guard works."""
    assert _client().get("/assets/../../../service/config.py").status_code in (403, 404)


def test_an_encoded_backslash_traversal_is_refused_by_our_guard():
    """The vector that actually reaches asset(): a backslash is not a URL path separator, so
    Starlette's {name} convertor passes it through untouched — but pathlib treats it as a
    directory separator on Windows. Measured 2026-08-01: without the guard,
    (_ASSETS / name).resolve() lands on the real service/config.py and FileResponse serves it.
    A stylesheet route must not become a file-read primitive inside a law firm's server."""
    r = _client().get("/assets/..%5C..%5C..%5Cservice%5Cconfig.py")
    assert r.status_code in (403, 404)
    assert "RagConfig" not in r.text


def test_a_null_byte_in_an_asset_name_is_a_404_like_every_other_bad_name():
    """`Path.resolve()` raises ValueError("embedded null character") -- unhandled, that is an
    HTTP 500 and a traceback in the appliance's log where every sibling case (a missing file, an
    encoded backslash, `..`, an absolute path, a 300-char name) returns a quiet 404. Measured
    2026-08-01 against real uvicorn: /assets/app.css%00.png and /assets/app%00.css both 500'd."""
    c = _client()
    for name in ("app.css%00.png", "app%00.css", "%00", "sub%00dir/app.css"):
        r = c.get("/assets/" + name)
        assert r.status_code == 404, f"/assets/{name} returned {r.status_code}, not 404"


def test_no_page_reaches_outside_the_contour():
    """`/` shares _CSS with most pages, but /legal/doc/{id} renders through report.py's own inline
    stylesheet and would not be caught by scanning the home page alone."""
    c = _client()
    for path in ("/", "/login", "/legal/search?q=залог", "/legal/draft", "/legal/documents",
                 "/legal/seed", "/legal/buffer"):
        html = c.get(path).text
        assert not EXTERNAL.findall(html), f"{path} reaches outside the contour"


def test_the_report_module_has_no_external_references():
    """render_report ships its own stylesheet; scan the source directly since reaching the page
    needs a stored analysis."""
    from pathlib import Path
    src = Path("integrations/legal/report.py").read_text(encoding="utf-8")
    assert not EXTERNAL.findall(src), "report.py reaches outside the contour"
