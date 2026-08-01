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


def test_a_path_outside_the_assets_directory_is_refused():
    """The asset route takes a filename from the URL; it must not become a file-read primitive
    inside a law firm's server."""
    r = _client().get("/assets/../../../service/config.py")
    assert r.status_code in (403, 404)
