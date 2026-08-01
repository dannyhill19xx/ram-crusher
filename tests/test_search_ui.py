"""The search screen is the application's front door (spec §4.1)."""
import re as _re
from urllib.parse import quote

from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.rag import build_index, search_clauses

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
    """The pilot starts with nothing indexed; an empty screen would read as a broken product.

    The call to action used to read "Перетащите папку с архивом документов" — a drag-and-drop that
    was never implemented, over a bulk seeder (integrations/legal/bulk.py) that had no route at
    all. It now names the loading it can actually perform and links to it."""
    html = _client(docs=[]).get("/").text
    assert "Загрузить папку с архивом" in html
    assert "/legal/seed" in html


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


# --- Defect 1: the relevance divider must reflect a REAL score gap, not a fixed position -------

def _dup_supply_docs(n=10):
    """Near-duplicate supply contracts: same template, only the lot number and the price digits
    differ -- a realistic holding archive of boilerplate contracts (measured 2026-08-01: exactly
    this shape produced 10 hits tied at an identical BM25 score against a 10-word query)."""
    def doc(i):
        return {"text": f"1. Поставщик обязуется передать Покупателю товар в количестве согласно "
                        f"партии номер {i}. 2. Покупатель обязуется принять и оплатить товар в "
                        f"течение тридцати дней. 3. Общая стоимость партии составляет "
                        f"{100000 + i} рублей без учета налогов.",
                "kind": "supply", "ref_id": f"supply{i}.pdf#p1", "title": f"Договор поставки № {i}",
                "page": 1}
    return [doc(i) for i in range(1, n + 1)]


def test_no_divider_when_all_results_score_alike():
    docs = _dup_supply_docs()
    q = "Поставщик обязуется передать Покупателю товар партии оплатить стоимость"

    hits = search_clauses(build_index(docs), q, k=10)
    scores = [h["score"] for h in hits]
    print("near-tie scores:", scores)
    assert len(hits) >= 6, "fixture must produce enough near-duplicate hits to be meaningful"
    # Prove the fixture really does tie before trusting the assertion below -- an assertion
    # against a fixture that doesn't tie would prove nothing.
    assert max(scores) - min(scores) < 1e-6, "fixture does not actually tie; fix the fixture"

    html = _client(docs).get(f"/?q={q}").text
    assert "Ниже — менее точные совпадения" not in html


def test_divider_appears_at_a_real_relevance_cliff():
    def relevant(i):
        return {"text": f"1. Залогодатель передает Залогодержателю в залог товары в обороте на "
                        f"складе номер {i}. 2. Стоимость предмета залога составляет "
                        f"{2000000 + i} рублей согласно описи товаров.",
                "kind": "pledge", "ref_id": f"pledge{i}.pdf#p1", "title": f"Договор залога № {i}",
                "page": 1}

    def offtopic(i):
        # Shares a couple of query words ("товар", "оборот...") but not the pledge vocabulary --
        # enough lexical overlap to survive the score>0 cut, not enough to rank near the pledges.
        return {"text": f"1. Поставщик передает Покупателю товар партии номер {i} на складе. "
                        f"2. Оплата товара производится в течение отчетного периода оборота "
                        f"средств {i}.",
                "kind": "supply", "ref_id": f"supply{i}.pdf#p1", "title": f"Договор поставки № {i}",
                "page": 1}

    docs = [relevant(1), relevant(2), relevant(3)] + [offtopic(i) for i in range(1, 8)]
    q = "залог товаров в обороте залогодержателю стоимость предмета залога"

    hits = search_clauses(build_index(docs), q, k=10)
    scores = [h["score"] for h in hits]
    print("cliff scores:", scores)
    drops = [(scores[i - 1] - scores[i]) / scores[i - 1] if scores[i - 1] > 0 else 0.0
             for i in range(1, len(scores))]
    print("drops between consecutive hits:", drops)
    cut = max(range(len(drops)), key=lambda i: drops[i]) + 1
    print(f"largest drop is at cut index {cut}, magnitude {drops[cut - 1]:.4f}")
    assert drops[cut - 1] >= 0.25, "fixture has no real cliff; fix the fixture, not the threshold"

    html = _client(docs).get(f"/?q={q}").text
    assert "Ниже — менее точные совпадения" in html


# --- Defect 2: the document-type checkboxes must actually filter, and round-trip -----------------

FILTER_DOCS = [
    {"text": "1. Поставка товара осуществляется партиями по согласованному графику отгрузки. "
             "2. Оплата товара производится в течение десяти дней.",
     "kind": "supply", "ref_id": "supply1.pdf#p1", "title": "Договор поставки № 1", "page": 1},
    {"text": "1. В обеспечение обязательств по поставке товара установлен залог имущества "
             "должника. 2. Стоимость предмета залога составляет 500000 рублей.",
     "kind": "pledge", "ref_id": "pledge2.pdf#p1", "title": "Договор залога № 2", "page": 1},
]


def test_a_checked_document_type_filters_the_results():
    q = "поставка товара"
    unfiltered = _client(FILTER_DOCS).get(f"/?q={q}").text
    assert "Договор поставки № 1" in unfiltered
    assert "Договор залога № 2" in unfiltered

    filtered = _client(FILTER_DOCS).get("/", params={"q": q, "kind": "supply"}).text
    assert "Договор поставки № 1" in filtered
    assert "Договор залога № 2" not in filtered


def test_the_active_filter_stays_checked_after_searching():
    html = _client(FILTER_DOCS).get("/", params={"q": "поставка", "kind": "pledge"}).text
    checked_tag = _re.search(r'<input type="checkbox" name="kind" value="pledge"[^>]*>', html)
    unchecked_tag = _re.search(r'<input type="checkbox" name="kind" value="supply"[^>]*>', html)
    assert checked_tag is not None and "checked" in checked_tag.group(0)
    assert unchecked_tag is not None and "checked" not in unchecked_tag.group(0)


def test_filtered_search_with_no_hits_offers_to_drop_the_filters():
    q = "поставка товара"
    html = _client(FILTER_DOCS).get("/", params={"q": q, "kind": "claim"}).text
    assert "Ничего не найдено" in html
    assert "фильтр" in html.lower()
    assert f"/?q={quote(q)}" in html
