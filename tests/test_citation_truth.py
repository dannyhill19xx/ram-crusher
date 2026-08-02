"""The real path — ingest -> index -> search -> cite — on a document shaped like a real one.

Why this file exists. A 557-test suite stayed green while search returned, for an ordinary
supply contract, a citation naming the wrong clauses over a body containing a clause copied in
from elsewhere in the same contract. Both halves of the product's central promise ("the exact
clause, quoted verbatim, with a checkable citation") were broken at once, and nothing caught it,
because EVERY search / document / buffer test hand-builds its index docs out of clean, unanchored
strings. No test drove `pages_to_docs(structure_aware=True)`, which is the only thing production
uses, and which is what puts the retrieval anchor into the indexed text.

The two shapes the old fixtures happened to miss:

- `tests/test_structure.py::CLAUSED` ends its heading with "г. Москва. " — a trailing period, so
  clause 1 begins a sentence and the citation finds it. A real extracted PDF heading has no
  trailing period, and then clause 1 vanishes from the citation while remaining visibly the first
  line of the body.
- `tests/test_clause_search.py::DOCS` has no heading at all and never goes through the splitter,
  so the anchor — which welds the price clause onto every part that lacks it — never appears.

Both are exercised here on purpose: the fixture below has a bare heading line, fourteen clauses,
and a rouble amount in clause 2, and it goes through the production entry point.
"""
import re

import pytest

from integrations.legal.citation import format_citation
from ramcrusher.store import ContextStore
from service.documents import pages_to_docs
from service.rag import build_index, search_clauses
from service.structure import MAX_WORDS, MIN_WORDS, clause_numbers_in, structure_split

# ---------------------------------------------------------------------------- fixtures

# A supply contract as pypdf actually hands it over: the heading line carries no terminating
# period (a PDF line break is not punctuation), clause 2 carries the amount, and the whole thing
# is comfortably past MIN_WORDS so structure_split really splits at the SHIPPED thresholds. A
# fixture below the threshold silently returns None and proves nothing; that has happened twice
# already in this branch's history, so the sizes are asserted below rather than assumed.
CONTRACT = (
    "ДОГОВОР ПОСТАВКИ № 44/2026 г. Москва "
    "1. Поставщик обязуется передать покупателю товар в согласованном сторонами ассортименте, "
    "количестве и комплектности согласно подписанной спецификации. "
    "2. Стоимость поставляемого товара составляет 250000 рублей без учёта налога на добавленную "
    "стоимость и стоимости доставки. "
    "3. Оплата производится в течение пяти банковских дней с даты подписания сторонами акта "
    "приёма-передачи товара. "
    "4. Неустойка за просрочку поставки составляет 0.15 процента от стоимости непоставленного "
    "товара за каждый день. "
    "5. Споры по настоящему договору рассматриваются в арбитражном суде города Москвы по месту "
    "нахождения ответчика. "
    "6. Договор вступает в силу с момента подписания уполномоченными представителями обеих "
    "сторон и действует год. "
    "7. Стороны обязуются сохранять конфиденциальность полученных при исполнении договора "
    "сведений в течение трёх лет. "
    "8. Приёмка товара по количеству и качеству оформляется актом в течение десяти рабочих дней "
    "с даты поставки. "
    "9. Все изменения и дополнения к настоящему договору действительны только при оформлении их "
    "в письменном виде. "
    "10. Стороны освобождаются от ответственности за неисполнение обязательств при наступлении "
    "обстоятельств непреодолимой силы. "
    "11. Уступка прав требования по настоящему договору третьим лицам допускается только с "
    "письменного согласия другой стороны. "
    "12. Договор составлен в двух экземплярах, имеющих равную юридическую силу, по одному "
    "экземпляру для каждой стороны. "
    "13. Переписка сторон по электронной почте признаётся юридически значимой для целей "
    "исполнения настоящего договора. "
    "14. К отношениям сторон применяется материальное право Российской Федерации без каких-либо "
    "изъятий и оговорок."
)

# A second contract so an amount really has to DISCRIMINATE between documents — that is the job
# the anchor was measured doing (0.188 -> 0.812), and a single-document index cannot test it.
OTHER = (
    "ДОГОВОР ОКАЗАНИЯ УСЛУГ № 7/2026 г. Казань "
    "1. Исполнитель обязуется оказать заказчику консультационные услуги в согласованном "
    "сторонами объёме и порядке. "
    "2. Стоимость услуг по настоящему договору составляет 980000 рублей за весь период его "
    "действия без налогов. "
    "3. Оплата услуг производится ежемесячно равными долями до десятого числа следующего "
    "календарного месяца. "
    "4. Пеня за просрочку оплаты услуг составляет одну трёхсотую ключевой ставки за каждый день "
    "просрочки платежа. "
    "5. Разногласия сторон разрешаются путём переговоров, а при недостижении согласия — в "
    "арбитражном суде Республики Татарстан. "
    "6. Настоящий договор действует до полного исполнения сторонами принятых на себя "
    "обязательств по нему. "
    "7. Исполнитель не вправе разглашать сведения, ставшие ему известными при оказании услуг "
    "заказчику по договору. "
    "8. Результат оказания услуг оформляется отчётом и актом, подписываемыми обеими сторонами "
    "договора ежемесячно. "
    "9. Изменение условий настоящего договора допускается исключительно по письменному "
    "соглашению обеих его сторон. "
    "10. Стороны не отвечают за неисполнение обязательств, вызванное обстоятельствами "
    "непреодолимой силы и их последствиями. "
    "11. Передача прав и обязанностей по настоящему договору третьим лицам без согласия "
    "недопустима. "
    "12. Договор подписан в двух подлинных экземплярах, по одному экземпляру для каждой из "
    "сторон договора. "
    "13. Уведомления направляются сторонами по адресам электронной почты, указанным в реквизитах "
    "настоящего договора. "
    "14. К настоящему договору применяется законодательство Российской Федерации без изъятий и "
    "дополнительных оговорок."
)

TITLE = "postavka_44_2026.pdf"
OTHER_TITLE = "uslugi_7_2026.pdf"
PRICE_MARKER = "250000"

# Independently written: what a HUMAN reads as "the first numbered clause in this block of text".
# Deliberately not clause_numbers_in — a test that re-uses the function under test can only prove
# it agrees with itself, and agreeing with itself is exactly what the shipped bug did.
_BODY_CLAUSE = re.compile(r"(?:(?<=\s)|^)(\d{1,3})\.\s")


def _body_clauses(text):
    return _BODY_CLAUSE.findall(text or "")


def _norm(text):
    return " ".join((text or "").split())


def _index(*contracts):
    """The PRODUCTION path: extracted pages -> structure-aware docs -> BM25 index."""
    docs = []
    for text, title in contracts:
        docs += pages_to_docs([{"page": 1, "text": text, "approx": False}],
                              source=title, structure_aware=True)
    return build_index(docs)


# ---------------------------------------------------------------------------- the fixture is real

def test_the_fixture_actually_exercises_the_shipped_thresholds():
    """Guard the guard. If the contract falls under MIN_WORDS or fails to split, every assertion
    below passes vacuously and this file goes back to proving nothing."""
    assert len(CONTRACT.split()) > MIN_WORDS
    assert len(OTHER.split()) > MIN_WORDS
    parts = structure_split(CONTRACT, title=TITLE)          # shipped defaults, no relaxed limits
    assert parts is not None and len(parts) >= 3, parts
    assert MAX_WORDS == 64                                  # sizing above assumes it
    # and the heading really is the un-terminated shape that hid the defect
    assert not CONTRACT.split("1.")[0].rstrip().endswith(".")


# ---------------------------------------------------------------------------- defect A: the citation

def test_a_clause_after_an_unterminated_heading_is_cited():
    """Defect A, at unit level: a PDF heading line has no trailing period, so clause 1 follows a
    WORD. The citation path required a sentence boundary and silently dropped it."""
    assert clause_numbers_in("ДОГОВОР ПОСТАВКИ № 44/2026 г. Москва "
                             "1. Поставщик передаёт товар. 2. Стоимость 250000 рублей.") \
        == ["1", "2"]


def test_the_citation_starts_at_the_clause_the_body_starts_at():
    """(i) The first clause number in the citation is the first clause number in the text shown.

    The shipped failure: body opened with "1. Поставщик обязуется…" under a citation reading
    «п. 2–4»."""
    hits = search_clauses(_index((CONTRACT, TITLE)), "поставка товара оплата неустойка", k=20)
    assert hits
    for h in hits:
        body = _body_clauses(h["text"])
        if not body:
            continue
        assert h["clause_nums"], f"body shows clauses {body} but the citation names none: {h}"
        assert h["clause_nums"][0] == body[0], (
            f"citation starts at п. {h['clause_nums'][0]} but the body starts at "
            f"п. {body[0]}: {h['text'][:120]!r}")


def test_the_citation_names_no_clause_the_body_does_not_show():
    hits = search_clauses(_index((CONTRACT, TITLE)), "поставка товара оплата неустойка", k=20)
    assert hits
    for h in hits:
        assert set(h["clause_nums"]) <= set(_body_clauses(h["text"])), h["text"][:160]


# ---------------------------------------------------------------------------- defect B: the body

def test_no_hit_carries_a_clause_from_outside_its_cited_range():
    """(ii) The anchor welds clause 2's price sentence onto every part that lacks it, so a part
    cited «п. 8–11» was DISPLAYED and EXPORTED opening with clause 2's wording. A lawyer pasting
    that into a contract inserts a clause the source does not contain."""
    hits = search_clauses(_index((CONTRACT, TITLE)), "договор поставки товара", k=20)
    assert hits
    offenders = [h for h in hits
                 if h["clause_nums"] and float(h["clause_nums"][0]) >= 4
                 and PRICE_MARKER in h["text"]]
    assert not offenders, (
        "a part cited from clause 4 onward is showing clause 2's price sentence: "
        + repr(offenders[0]["text"][:160]))


def test_the_body_does_not_open_with_the_filename():
    """(iii) The retrieval anchor prefixes the document title. A quotation that opens with
    "postavka_44_2026.pdf." is not the document's wording."""
    hits = search_clauses(_index((CONTRACT, TITLE)), "договор поставки товара", k=20)
    assert hits
    for h in hits:
        assert not h["text"].lstrip().startswith(TITLE), h["text"][:120]
        assert TITLE not in h["text"], h["text"][:120]


def test_every_hit_is_a_verbatim_run_of_the_source():
    """The whole promise in one assertion: what the UI shows and the DOCX exports must occur, word
    for word, in the archived document."""
    source = _norm(CONTRACT)
    hits = search_clauses(_index((CONTRACT, TITLE)), "договор поставки товара оплата", k=20)
    assert hits
    for h in hits:
        assert _norm(h["text"]) in source, h["text"][:160]


# ---------------------------------------------------------------------------- the anchor still works

def test_the_amount_still_selects_the_right_contract():
    """The anchor is a MEASURED retrieval win (0.188 -> 0.812) and must survive the separation.

    The test that proves it is still in the index, not merely still in the source code: the query
    is the DOCUMENT selector alone — an amount that appears in exactly one clause of one contract
    — and it must still reach parts whose own words never mention it. Strip the anchor and those
    parts score zero on this query, because "250000" and "рублей" occur nowhere in them; that is
    precisely the 0.406 -> 0.188 collapse the anchor was built to undo."""
    store = _index((CONTRACT, TITLE), (OTHER, OTHER_TITLE))
    hits = search_clauses(store, "250000 рублей", k=10)
    assert hits
    assert hits[0]["title"] == TITLE, hits[0]
    reached = [h for h in hits if h["title"] == TITLE and PRICE_MARKER not in h["text"]]
    assert reached, ("only the price clause itself was reachable by the amount — the anchor is "
                     "no longer in the indexed text")


def test_the_indexed_text_still_carries_the_anchor():
    """Same guarantee, stated against the index directly: retrieval text is unchanged, only the
    quotation was pulled out of it."""
    store = _index((CONTRACT, TITLE))
    anchored = [c for c in store.chunks if PRICE_MARKER in c.text]
    assert len(anchored) == len(store.chunks), (
        "every part's INDEXED text must still carry the identifying amount")
    assert all(c.text.startswith(TITLE) for c in store.chunks)


def test_the_quotation_survives_a_real_file_on_disk(tmp_path):
    """From a FILE, the way both production entry points do it (`integrations/legal/bulk.py`
    seed_folder and the single-document upload route both call pages_to_docs(structure_aware=True)
    and hand the dicts straight to ingest_docs). A `quote` lost anywhere along that wiring would
    fall back to the anchored text and nothing else would notice."""
    from service.documents import ingest_document

    path = tmp_path / "postavka.txt"
    path.write_text(CONTRACT, encoding="utf-8")
    store = build_index(ingest_document(str(path), structure_aware=True))
    assert any(c.quote for c in store.chunks)
    for hit in search_clauses(store, "неустойка просрочка поставки", k=20):
        assert _norm(hit["text"]) in _norm(CONTRACT)


# ---------------------------------------------------------------------------- multi-window fallback

def test_a_doc_that_splits_into_several_windows_drops_its_quotation():
    """`ContextStore.ingest_docs` re-splits doc["text"] into chunk_tokens-word windows. With
    MAX_WORDS=64 parts that is 1:1 in practice but NOT guaranteed. When it is not, the parallel
    quotation describes the whole doc and cannot be aligned to any single window, so it is dropped
    and the chunk speaks for itself — a body belonging to a different window is never emitted."""
    words = " ".join(f"сл{i}" for i in range(60))
    store = ContextStore(chunk_tokens=20, overlap=0)
    store.ingest_docs([{"text": words, "quote": "цитата целиком"}])
    assert len(store.chunks) == 3
    assert all(c.quote is None for c in store.chunks)
    assert all("цитата" not in c.text for c in store.chunks)


def test_a_doc_that_stays_one_window_keeps_its_quotation():
    store = ContextStore(chunk_tokens=256, overlap=0)
    store.ingest_docs([{"text": "анкор. 1. Первый пункт.", "quote": "1. Первый пункт."}])
    assert [c.quote for c in store.chunks] == ["1. Первый пункт."]


def test_a_doc_without_a_quotation_behaves_exactly_as_before():
    """Every existing caller, every existing fixture and the other tenant pass no quotation."""
    store = ContextStore(chunk_tokens=256, overlap=0)
    store.ingest_docs([{"text": "1. Первый пункт. 2. Второй пункт."}])
    assert [c.quote for c in store.chunks] == [None]
    hits = search_clauses(store, "первый пункт", k=5)
    assert hits and hits[0]["text"] == "1. Первый пункт. 2. Второй пункт."


# ---------------------------------------------------------------------------- numbering restarts

RESTART = CONTRACT + (
    " ПРИЛОЖЕНИЕ № 1 К ДОГОВОРУ ПОСТАВКИ "
    "1. Спецификация определяет наименование, количество и цену каждой позиции поставляемого "
    "товара. "
    "2. Сроки поставки каждой партии товара согласовываются сторонами в отдельной заявке "
    "покупателя. "
    "3. Приложение является неотъемлемой частью договора поставки и подписывается обеими "
    "сторонами."
)


def test_a_numbering_restart_is_visible_in_the_returned_clause_numbers():
    """`format_citation` renders nums[0]–nums[-1] in order of APPEARANCE. When an annex restarts
    the numbering inside one part, those endpoints run backwards ("п. 14–2"). Pinned here as an
    engine fact so the app-side renderer has something to be fixed against."""
    hits = search_clauses(_index((RESTART, TITLE)), "спецификация приложение договор", k=20)
    assert hits
    straddling = [h for h in hits
                  if any(float(b) < float(a)
                         for a, b in zip(h["clause_nums"], h["clause_nums"][1:]))]
    assert straddling, "expected at least one part to straddle the annex's renumbering"


def test_a_rendered_range_never_runs_backwards():
    """Was a non-strict xfail while the fix sat in another file's scope. Marker removed once
    `format_citation` landed the ordering check: a NON-STRICT xfail that regresses silently
    reverts to xfail and fails nothing, so it is not a guard — it is a note that looks like one."""
    hits = search_clauses(_index((RESTART, TITLE)), "спецификация приложение договор", k=20)
    for h in hits:
        cite = format_citation(h["title"], h["page"], h["clause_nums"])
        m = re.search(r"п\. ([\d.]+)–([\d.]+)", cite)
        if m:
            assert float(m.group(1)) <= float(m.group(2)), cite
