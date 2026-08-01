"""The buffer's payoff: collected wordings leave as a document a lawyer can edit."""
import io
import re

from docx import Document
from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.rag import build_index

DOCS = [{"text": "1. Предметом договора является залог товаров в обороте.",
         "kind": "pledge", "ref_id": "z1.pdf#p2.1", "title": "Договор залога № 88", "page": 2},
        {"text": "2. Неустойка не может превышать 1% от суммы задолженности за каждый день просрочки.",
         "kind": "penalty", "ref_id": "z1.pdf#p3.1", "title": "Договор залога № 88", "page": 3}]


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


# --- FIX 1: the collection can only grow ---------------------------------------------------

def test_removing_a_part_takes_it_out_of_the_buffer_and_the_export():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p3.1"})

    r = c.post("/legal/buffer/remove", data={"doc_id": "z1.pdf#p2.1"}, follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/legal/buffer"

    page = c.get("/legal/buffer").text
    assert "залог товаров в обороте" not in page             # removed wording is GONE
    assert "не может превышать" in page                                # the other survives

    r = c.get("/legal/buffer/export")
    text = "\n".join(p.text for p in Document(io.BytesIO(r.content)).paragraphs)
    assert "залог товаров в обороте" not in text              # ... and out of the DOCX too
    assert "не может превышать" in text


def test_clearing_the_buffer_empties_it_and_export_goes_back_to_400():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p3.1"})

    r = c.post("/legal/buffer/clear", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/legal/buffer"

    page = c.get("/legal/buffer").text
    assert "залог товаров в обороте" not in page
    assert "не может превышать" not in page
    assert "Буфер пуст" in page                                # empty-state message, not a blank list

    assert c.get("/legal/buffer/export").status_code == 400


def test_removing_a_doc_id_not_in_the_buffer_is_a_silent_success():
    """The buffer is SHARED across the whole team: two lawyers can both click "Убрать" on the same
    item. The second request's doc_id is no longer present, but that is not a mistake from the
    second lawyer's point of view -- the outcome they wanted (this item gone) already holds. Treating
    a race as a 404 would surface a false error for a perfectly ordinary shared-buffer interaction,
    so removal is idempotent the same way buffer_add's dedup-by-doc_id already is."""
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p3.1"})

    r = c.post("/legal/buffer/remove", data={"doc_id": "not-in-the-buffer"}, follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/legal/buffer"

    # unaffected: the item that WAS there is still there
    assert "не может превышать" in c.get("/legal/buffer").text


# --- FIX 2: every export is called draft.docx ----------------------------------------------

_FILENAME_RE = re.compile(r'filename="(draft-\d+-[0-9a-f]{8})-\d{8}-\d{6}\.docx"')


def test_export_filename_is_no_longer_the_hardcoded_draft_docx():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    r = c.get("/legal/buffer/export")
    cd = r.headers["content-disposition"]
    assert cd != 'attachment; filename="draft.docx"'
    assert _FILENAME_RE.search(cd), cd                        # ASCII filename=, deterministic shape


def test_two_exports_with_different_buffer_contents_get_different_filenames():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    r1 = c.get("/legal/buffer/export")
    stable1 = _FILENAME_RE.search(r1.headers["content-disposition"]).group(1)

    c.post("/legal/buffer/remove", data={"doc_id": "z1.pdf#p2.1"})
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p3.1"})
    r2 = c.get("/legal/buffer/export")
    stable2 = _FILENAME_RE.search(r2.headers["content-disposition"]).group(1)

    # compared on the deterministic, buffer-derived part -- not the trailing timestamp, so this
    # assertion holds without freezing the clock.
    assert stable1 != stable2
