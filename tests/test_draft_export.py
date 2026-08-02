"""The buffer's payoff: collected wordings leave as a document a lawyer can edit."""
import io
import re

import pytest
from docx import Document
from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.rag import build_index

DOCS = [{"text": "1. Предметом договора является залог товаров в обороте.",
         "kind": "pledge", "ref_id": "z1.pdf#p2.1", "title": "Договор залога № 88", "page": 2},
        {"text": "2. Неустойка не может превышать 1% от суммы задолженности за каждый день просрочки.",
         "kind": "penalty", "ref_id": "z1.pdf#p3.1", "title": "Договор залога № 88", "page": 3}]


def _client(docs=None):
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]),
                           index=build_index(docs if docs is not None else DOCS))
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


# --- Defect 2: an XML-illegal codepoint in ordinary archive text poisoned the shared buffer ------
#
# Reproduced 2026-08-01: a .txt saved by Notepad as "Unicode" (UTF-16 LE) is read by
# service.documents.extract_txt as UTF-8 with errors="replace"; the NUL bytes of the UTF-16
# encoding are valid UTF-8 and survive (10 of them in a one-line contract), and ContextStore's
# `text.split()` whitespace normalisation does not remove them because NUL is not whitespace.
# POST /legal/buffer/add -> 303, GET /legal/buffer -> 200, GET /legal/buffer/export -> 500, and
# 500 on every retry: the item stayed in the SHARED team buffer and nobody could export a draft.

POISON = {"\x00": "NUL from a UTF-16 file read as UTF-8",
          "\x0b": "vertical tab",
          "\x01": "start-of-heading",
          "\x1b": "escape",
          "￾": "non-character U+FFFE",
          "\ud800": "lone surrogate"}


def _poisoned_docs(ch):
    return [{"text": f"1. Предметом{ch} договора является залог товаров в обороте.",
             "kind": "pledge", "ref_id": "z1.pdf#p2.1", "title": "Договор залога № 88", "page": 2}]


@pytest.mark.parametrize("ch", list(POISON), ids=[POISON[c].split()[0] for c in POISON])
def test_export_survives_an_xml_illegal_codepoint_in_archive_text(ch):
    """The real HTTP path, end to end — add, view, export. Every one of these produced a 500."""
    c = _client(_poisoned_docs(ch))
    assert c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"},
                  follow_redirects=False).status_code == 303
    assert c.get("/legal/buffer").status_code == 200
    r = c.get("/legal/buffer/export")
    assert r.status_code == 200, f"{POISON[ch]} still kills the export"
    text = "\n".join(p.text for p in Document(io.BytesIO(r.content)).paragraphs)
    assert "залог товаров в обороте" in text                  # the wording still arrives
    assert ch not in text


# \x0b and \x0c are the two the pipeline already handles: ContextStore.ingest_docs normalises
# whitespace with `text.split()`, which treats them as whitespace and drops them before the
# wording ever reaches the buffer. They stay in the survival test above (that path must keep
# working) but they cannot produce a "this quotation was altered" note, because by the time the
# export sees the text nothing about it differs from what the index holds.
REACHES_THE_BUFFER = [c for c in POISON if c not in "\x0b\x0c"]


@pytest.mark.parametrize("ch", REACHES_THE_BUFFER,
                         ids=[POISON[c].split()[0] for c in REACHES_THE_BUFFER])
def test_the_export_says_the_quotation_was_altered(ch):
    """The product sells VERBATIM quotations with citations. A character we could not put in the
    .docx must not disappear silently — the lawyer has to know this passage differs from the
    source before they rely on it."""
    c = _client(_poisoned_docs(ch))
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    r = c.get("/legal/buffer/export")
    text = "\n".join(p.text for p in Document(io.BytesIO(r.content)).paragraphs)
    assert "�" in text, "the altered position is not marked in the text"
    assert "сверьтесь с оригиналом" in text, "no warning that the quotation differs from the source"


def test_a_vertical_tab_reaching_the_builder_directly_is_still_survivable():
    """Whitespace normalisation removes \\x0b before the buffer sees it, so the HTTP path above
    cannot exercise it. The builder is still the last line of defence for every other caller —
    `webapp.py` hands it text straight from `build_docx`'s model output too."""
    from integrations.legal.docx_export import build_draft_docx
    data = build_draft_docx("Проект", "Пункт\x0bтекст")
    text = "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    assert "Пункт" in text and "\x0b" not in text and "сверьтесь с оригиналом" in text


def test_a_clean_export_carries_no_such_warning():
    """A warning on every document is a warning nobody reads."""
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    r = c.get("/legal/buffer/export")
    text = "\n".join(p.text for p in Document(io.BytesIO(r.content)).paragraphs)
    assert "сверьтесь с оригиналом" not in text


def test_the_shared_buffer_is_not_poisoned_permanently():
    """The failure was not one 500 but a shared draft nobody could export until an operator
    bisected the buffer by hand."""
    c = _client(_poisoned_docs("\x00") + [DOCS[1]])
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p3.1"})
    for _ in range(3):
        assert c.get("/legal/buffer/export").status_code == 200
    text = "\n".join(p.text for p in Document(io.BytesIO(
        c.get("/legal/buffer/export").content)).paragraphs)
    assert "не может превышать" in text          # the innocent item is still exportable alongside


def test_the_buffer_page_shows_which_item_was_altered():
    """The UI gave no clue which of N collected wordings was at fault. The replacement character
    sits at the exact position, in the same list the lawyer is looking at."""
    c = _client(_poisoned_docs("\x00"))
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    assert "�" in c.get("/legal/buffer").text


def test_the_risk_report_export_is_protected_too():
    """`build_docx` renders model output and extracted contract fields; the same codepoint from the
    same archive reaches it by a different route."""
    from integrations.legal.docx_export import build_docx
    data = build_docx({"source": "c\x00.pdf", "pages": 2,
                       "card": {"предмет": "поставка\x0b товара"},
                       "risks": {"flags": ["Штраф\x01"], "missing_protections": ["форс-мажор￾"]},
                       "review": {"broken_references": ["7.3"], "issues": ["нестыковка\ud800"]},
                       "summary": "Итог\x00."})
    text = "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    assert "поставка" in text and "Штраф" in text and "форс-мажор" in text
    assert "сверьтесь с оригиналом" in text
