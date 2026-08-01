"""The search screen is the application's front door (spec §4.1)."""
from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.rag import build_index

DOCS = [{"text": "1. Предметом договора является залог товаров в обороте. "
                 "2. Стоимость предмета залога 45000000 рублей.",
         "kind": "pledge", "ref_id": "z1.pdf#p2", "title": "Договор залога № 88", "page": 2}]


def _client(docs=DOCS):
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(docs))
    return TestClient(app)


def test_root_is_the_search_screen():
    html = _client().get("/").text
    assert "Поиск по" in html
    assert 'name="q"' in html


def test_search_returns_the_part_with_a_range_citation():
    html = _client().get("/?q=залог товаров в обороте").text
    assert "Договор залога № 88 · стр. 2 · п. 1–2" in html
    assert "залог товаров в обороте" in html


def test_matched_words_are_highlighted():
    assert "<mark>" in _client().get("/?q=залог").text


def test_each_hit_offers_the_three_actions():
    html = _client().get("/?q=залог").text
    for label in ("Открыть", "Скопировать", "Вставить в проект"):
        assert label in html


def test_empty_archive_shows_the_seeding_call_to_action_not_a_blank_page():
    """The pilot starts with nothing indexed; an empty screen would read as a broken product."""
    html = _client(docs=[]).get("/").text
    assert "Перетащите папку" in html


def test_a_query_with_no_matches_says_so_plainly():
    html = _client().get("/?q=квантовая хромодинамика").text
    assert "Ничего не найдено" in html


def test_document_text_is_escaped_not_injected():
    """Document text is untrusted input: a contract named or worded with markup must not become
    live HTML inside a law firm's browser."""
    docs = [{"text": "1. Условие <script>alert(1)</script> о залоге.",
             "kind": "pledge", "ref_id": "x.pdf#p1", "title": "<b>Договор</b>", "page": 1}]
    html = _client(docs).get("/?q=залоге").text
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
