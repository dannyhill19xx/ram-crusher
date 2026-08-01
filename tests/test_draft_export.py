"""The buffer's payoff: collected wordings leave as a document a lawyer can edit."""
import io

from docx import Document
from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.rag import build_index

DOCS = [{"text": "1. Предметом договора является залог товаров в обороте.",
         "kind": "pledge", "ref_id": "z1.pdf#p2.1", "title": "Договор залога № 88", "page": 2}]


def _client():
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(DOCS))
    return TestClient(app)


def test_adding_a_part_shows_it_in_the_buffer():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    assert "залог товаров в обороте" in c.get("/legal/buffer").text


def test_buffer_export_returns_a_docx():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    r = c.get("/legal/buffer/export")
    assert r.status_code == 200
    assert "wordprocessingml" in r.headers["content-type"]
    assert len(r.content) > 0


def test_exporting_an_empty_buffer_is_a_clear_error_not_a_blank_file():
    assert _client().get("/legal/buffer/export").status_code == 400


def test_adding_an_unknown_part_is_rejected():
    assert _client().post("/legal/buffer/add", data={"doc_id": "nope"}).status_code == 404


def test_citation_survives_into_the_docx():
    """The product's core promise: not just non-empty bytes, but the wording AND its rendered
    citation string both present in the exported document's text."""
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    r = c.get("/legal/buffer/export")
    text = "\n".join(p.text for p in Document(io.BytesIO(r.content)).paragraphs)
    assert "залог товаров в обороте" in text
    assert "Договор залога № 88 · стр. 2 · п. 1" in text


def test_draft_is_marked_as_a_draft():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    r = c.get("/legal/buffer/export")
    text = "\n".join(p.text for p in Document(io.BytesIO(r.content)).paragraphs)
    assert "Требует проверки юристом" in text


def test_adding_the_same_part_twice_does_not_duplicate_it_in_the_export():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    r = c.get("/legal/buffer/export")
    text = "\n".join(p.text for p in Document(io.BytesIO(r.content)).paragraphs)
    assert text.count("залог товаров в обороте") == 1


def test_buffer_is_visible_from_the_search_screen():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    home = c.get("/").text
    assert "/legal/buffer" in home
    assert ">1<" in home or "(1)" in home
