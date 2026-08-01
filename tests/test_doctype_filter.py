"""Defect 2: the document-type filter was a dead control in production.

`webapp.analyze_and_store` called `pages_to_docs(..., structure_aware=True)` with no `kind=`, and
`service/documents.pages_to_docs` defaults `kind="doc"`. Every uploaded document was therefore
`"doc"`, and all thirteen DOC_TYPES keys were unmatchable: searching with `kind=supply` for a real
supply contract returned "Ничего не найдено" while the same query unfiltered returned it.

`tests/test_search_ui.py::test_a_checked_document_type_filters_the_results` passed throughout,
because its fixture hand-injects `"kind": "supply"` into a hand-built index. That is the blindness
this file exists to remove: EVERY test here goes through the real upload route.
"""
import pytest
from fastapi.testclient import TestClient

from integrations.legal.store import LegalStore
from integrations.legal.webapp import create_legal_app

SUPPLY = ("ДОГОВОР ПОСТАВКИ № 17\n"
          "г. Москва\n"
          "1. Поставщик обязуется передать Покупателю товар партиями по согласованному графику "
          "отгрузки со склада, а Покупатель обязуется принять и оплатить товар.\n"
          "2. Оплата производится в течение десяти банковских дней с даты поставки партии.\n"
          "3. За просрочку оплаты начисляется неустойка один процент за каждый день.")

# No rule in doctypes matches this: no heading, no contract vocabulary the classifier knows.
UNRECOGNISED = ("СЛУЖЕБНАЯ ЗАПИСКА\n"
                "1. Прошу согласовать перенос сроков выполнения работ по объекту на складе.\n"
                "2. Ответственный исполнитель уведомлен о переносе.")


def _fake(system, context, question, max_tokens):
    if "Верни JSON" in question:
        yield '{"тип_договора":"поставка","сумма":null}'
    elif "рисковые условия" in question:
        yield "- Неустойка без предела"
    else:
        yield "выжимка"


def _client(tmp_path):
    app = create_legal_app(_fake, store=LegalStore(str(tmp_path / "l.db")),
                           upload_dir=str(tmp_path / "up"))
    return app, TestClient(app)


def _upload(client, name, text):
    return client.post("/legal/analyze",
                       files={"file": (name, text.encode("utf-8"), "text/plain")})


def test_an_uploaded_contract_is_found_through_its_type_filter(tmp_path):
    """The proven end-to-end defect: upload a real supply contract, filter by `supply`, get
    nothing — while the identical unfiltered query returns it."""
    app, c = _client(tmp_path)
    _upload(c, "postavka.txt", SUPPLY)
    q = "поставка товара отгрузка"

    unfiltered = c.get("/", params={"q": q}).text
    assert "postavka.txt" in unfiltered, "fixture is wrong: the document must match unfiltered"

    filtered = c.get("/", params={"q": q, "kind": "supply"}).text
    assert "postavka.txt" in filtered
    assert "Ничего не найдено" not in filtered


def test_the_filter_still_excludes_other_types(tmp_path):
    """A filter that matches everything would pass the test above and still be broken."""
    app, c = _client(tmp_path)
    _upload(c, "postavka.txt", SUPPLY)
    wrong = c.get("/", params={"q": "поставка товара отгрузка", "kind": "lease"}).text
    assert "postavka.txt" not in wrong
    assert "Ничего не найдено" in wrong


def test_no_uploaded_chunk_keeps_the_untyped_default(tmp_path):
    """`kind="doc"` is invisible to every one of the thirteen filters — the defect itself."""
    app, c = _client(tmp_path)
    _upload(c, "postavka.txt", SUPPLY)
    kinds = {ch.kind for ch in app.state.index.chunks}
    assert kinds == {"supply"}, f"uploaded chunks carry {kinds}"


def test_an_unrecognised_document_is_filed_as_other_not_left_untyped(tmp_path):
    """ТКП §4.3: a document whose type is not recognised is marked «Прочее» rather than assigned
    an arbitrary category — because a wrong type hides it from filtered search. Left as `doc` it
    is hidden from EVERY filter, which is worse than either."""
    app, c = _client(tmp_path)
    _upload(c, "zapiska.txt", UNRECOGNISED)
    assert {ch.kind for ch in app.state.index.chunks} == {"other"}

    found = c.get("/", params={"q": "перенос сроков работ склад", "kind": "other"}).text
    assert "zapiska.txt" in found


def test_two_uploads_of_different_types_stay_separable(tmp_path):
    app, c = _client(tmp_path)
    _upload(c, "postavka.txt", SUPPLY)
    _upload(c, "zapiska.txt", UNRECOGNISED)
    q = "поставка товара склад сроки"

    supply_only = c.get("/", params={"q": q, "kind": "supply"}).text
    assert "postavka.txt" in supply_only and "zapiska.txt" not in supply_only

    other_only = c.get("/", params={"q": q, "kind": "other"}).text
    assert "zapiska.txt" in other_only and "postavka.txt" not in other_only

    both = c.get("/", params={"q": q, "kind": ["supply", "other"]}).text
    assert "postavka.txt" in both and "zapiska.txt" in both
