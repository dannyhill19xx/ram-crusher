"""Following a citation. The result list shows a part; clicking it must land on that part inside
the whole document, with the surrounding clauses readable."""
import re

from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.rag import build_index

DOCS = [
    {"text": "1. Предметом договора является залог товаров в обороте.",
     "kind": "pledge", "ref_id": "z1.pdf#p2.1", "title": "Договор залога № 88", "page": 2},
    {"text": "2. Стоимость предмета залога 45000000 рублей.",
     "kind": "pledge", "ref_id": "z1.pdf#p2.2", "title": "Договор залога № 88", "page": 2},
    {"text": "3. Залогодатель обязуется поддерживать неснижаемый остаток.",
     "kind": "pledge", "ref_id": "z1.pdf#p3.1", "title": "Договор залога № 88", "page": 3},
]


def _client():
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(DOCS))
    return TestClient(app)


def test_shows_every_part_of_the_requested_document():
    html = _client().get("/legal/doc?src=z1.pdf").text
    assert "залог товаров в обороте" in html
    assert "45000000" in html
    assert "неснижаемый остаток" in html


def test_marks_the_requested_part_as_current():
    html = _client().get("/legal/doc?src=z1.pdf&part=z1.pdf%23p2.2").text
    assert 'id="z1.pdf#p2.2"' in html
    assert "current" in html


def test_parts_are_ordered_by_page():
    html = _client().get("/legal/doc?src=z1.pdf").text
    assert html.index("залог товаров") < html.index("неснижаемый остаток")


def test_unknown_document_is_a_404_not_an_empty_page():
    assert _client().get("/legal/doc?src=nope.pdf").status_code == 404


def test_document_view_carries_page_citations():
    html = _client().get("/legal/doc?src=z1.pdf").text
    assert "стр. 2" in html and "стр. 3" in html


# --- Defect A: the "Открыть" link must survive a REAL browser request, not a hand-built URL ------
#
# ref_id is "z1.pdf#p2.2" -- if the href is built with html.escape() alone (no percent-encoding),
# the emitted href is "/legal/doc?src=z1.pdf&part=z1.pdf#p2.2". A browser (and TestClient, which
# models real HTTP semantics here) treats everything from "#" onward as a FRAGMENT: it never
# reaches the server. `part` arrives as "z1.pdf" -- a bare page hit `search_clauses` never returns
# since a real ref_id always carries "#p2.2" -- so the document opens with no part ever marked
# `current`. This test goes through the RENDERED button on the actual search page, not a hand-built
# URL, so it catches exactly that mistake; a hand-written "%23" (as in the tests above) cannot.
def test_the_rendered_open_button_lands_on_the_marked_current_part():
    search_html = _client().get("/?q=45000000").text
    m = re.search(r'<a href="([^"]*/legal/doc\?[^"]*)"', search_html)
    assert m, "no 'Открыть' link found on the search results page"
    href = m.group(1).replace("&amp;", "&")  # href is HTML-attribute-escaped, not itself a URL
    doc_html = _client().get(href).text
    assert 'id="z1.pdf#p2.2"' in doc_html
    assert re.search(r'class="hit current"[^>]*id="z1\.pdf#p2\.2"', doc_html), (
        "the part the citation pointed to was not marked current -- "
        f"requested href was {href!r}")


# --- Defect B: a chunk with no ref_id has no identity and must not merge documents together ------

def test_ref_id_less_chunks_from_different_documents_are_not_merged():
    """(c.ref_id or "").split("#")[0] maps EVERY ref_id-less chunk to the same key "". Two
    unrelated documents that both lack ref_id must not collapse onto one /legal/doc?src= page."""
    docs = [
        {"text": "1. Первый безымянный документ про поставку. 2. Условие про оплату.",
         "kind": "supply", "title": "Документ А без ref_id", "page": 1},
        {"text": "1. Второй безымянный документ про залог. 2. Условие про неустойку.",
         "kind": "pledge", "title": "Документ Б без ref_id", "page": 1},
    ]
    client = TestClient(create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]),
                                         index=build_index(docs)))
    assert client.get("/legal/doc?src=").status_code == 404
    assert client.get("/legal/doc?src= ").status_code == 404


# --- Defect C: the lawyer arrived from a query; the document page must highlight it too ----------

def test_document_view_highlights_the_query_terms():
    html = _client().get("/legal/doc?src=z1.pdf&q=неснижаемый").text
    assert "<mark>" in html


def test_document_view_renders_fine_with_no_query_at_all():
    html = _client().get("/legal/doc?src=z1.pdf").text
    assert "неснижаемый остаток" in html
    assert "<mark>" not in html
