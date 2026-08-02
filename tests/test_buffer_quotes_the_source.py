"""What lands in the shared draft — and therefore in the DOCX a lawyer sends out — must be the
document's OWN words under its own citation.

`structure_split` welds an identity ANCHOR onto every indexed part: a sentence carrying the
document title and a currency amount, which restores document identity for retrieval (measured,
clause grounding 0.406 -> 0.812). The anchor is a retrieval device. `anchor_parts` picks the
sentence with the amount, and in a contract that sentence IS one of the clauses -- usually clause
2, the price. Commit ce0e7f8 separated the two strings at the engine seam: `Chunk.quote` now holds
the document's own wording, `None` when there is no anchor and `None` when one doc was split
across several index windows (there is no honest span mapping then, so callers fall back to
`Chunk.text`). `search_clauses` already returns the quote as `hit["text"]`.

Two places in the app still read `chunk.text` directly, and both are the export path: the buffer
(`POST /legal/buffer/add` -> `GET /legal/buffer/export`) and the document view. So the search hit
a lawyer READ was the honest clause while the wording they PASTED into an outgoing document opened
with a price sentence from a clause outside the cited range.

Every other search / document / buffer test in this suite hand-builds its index docs out of clean,
unanchored strings, so none of them can see this. This file goes through the production entry
point: `pages_to_docs(..., structure_aware=True)` on a contract with a bare heading line (a PDF
line break is not punctuation) and a rouble amount in clause 2.
"""
import io
import re

import pytest
from docx import Document
from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.documents import pages_to_docs
from service.rag import build_index
from service.structure import MIN_WORDS, structure_split_pairs

TITLE = "postavka_44_2026.pdf"
PRICE = "250000"

# A supply contract exactly as pypdf hands one over: the heading carries no terminating period,
# clause 2 carries the amount the anchor will latch onto, and the body is comfortably past
# MIN_WORDS so structure_split really splits at the SHIPPED thresholds.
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

# Independently written: what a HUMAN reads as "the numbered clauses in this block of text".
# Deliberately not clause_numbers_in -- a test that reuses the function under test can only prove
# the function agrees with itself.
_BODY_CLAUSE = re.compile(r"(?:(?<=\s)|^)(\d{1,3})\.\s")


def _docs():
    return pages_to_docs([{"page": 1, "text": CONTRACT, "approx": False}],
                         source=TITLE, structure_aware=True)


def _client(docs):
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(docs))
    return TestClient(app)


def test_the_fixture_really_produces_anchored_parts():
    """Guard the guard. If the contract falls under MIN_WORDS, fails to split, or the anchor never
    fires, every assertion below passes vacuously."""
    assert len(CONTRACT.split()) > MIN_WORDS
    pairs = structure_split_pairs(CONTRACT, title=TITLE)
    assert pairs is not None and len(pairs) >= 2, "the fixture did not split"
    anchored = [(idx, q) for idx, q in pairs if q is not None and idx != q]
    assert anchored, "no part carries an anchor; this file would prove nothing"
    # And the anchor really does weld clause 2's price onto a part that does not contain it.
    smuggled = [(idx, q) for idx, q in anchored if PRICE in idx and PRICE not in q]
    assert smuggled, f"the anchor never smuggled the {PRICE} price sentence anywhere"

    docs = _docs()
    assert any(d.get("quote") for d in docs), "pages_to_docs produced no quote at all"


def _price_bearing_part(docs):
    """The indexed part whose ANCHOR carries the price although its own words do not."""
    for d in docs:
        q = d.get("quote")
        if q is not None and PRICE in d["text"] and PRICE not in q:
            return d
    pytest.fail("no anchored part smuggles the price; fix the fixture, not the assertion")


def test_the_exported_docx_quotes_the_clause_it_cites_not_the_anchor():
    docs = _docs()
    part = _price_bearing_part(docs)
    c = _client(docs)

    assert c.post("/legal/buffer/add", data={"doc_id": part["ref_id"]}).status_code == 200
    r = c.get("/legal/buffer/export")
    assert r.status_code == 200
    text = "\n".join(p.text for p in Document(io.BytesIO(r.content)).paragraphs)

    body = part["quote"]
    cited = _BODY_CLAUSE.findall(body)
    assert "2" not in cited, "fixture drifted: this part IS clause 2, so it may quote the price"
    assert PRICE not in text, (
        "the exported draft quotes clause 2's price sentence under a part that cites clauses "
        f"{cited} -- the anchor was exported as the archive's verbatim wording:\n{text}")
    assert body.split(". ")[0][:40] in text, "the part's own wording did not reach the export"


def test_the_buffer_page_shows_the_source_wording_not_the_anchor():
    docs = _docs()
    part = _price_bearing_part(docs)
    c = _client(docs)
    c.post("/legal/buffer/add", data={"doc_id": part["ref_id"]})
    assert PRICE not in c.get("/legal/buffer").text


def test_the_buffers_clause_numbers_describe_the_words_on_screen():
    """`clause_nums` fed the citation. Derived from the anchored string it named clause 2 over a
    body that never shows clause 2."""
    docs = _docs()
    part = _price_bearing_part(docs)
    c = _client(docs)
    c.post("/legal/buffer/add", data={"doc_id": part["ref_id"]})
    item = c.app.state.buffer.items()[0]
    shown = set(_BODY_CLAUSE.findall(item["text"]))
    named = {str(n) for n in item["clause_nums"]}
    assert named <= shown, (
        f"the buffer citation names clauses {sorted(named - shown)} that its own text does not "
        f"contain (text starts: {item['text'][:80]!r})")


def test_the_document_view_shows_the_source_wording_not_the_anchor():
    docs = _docs()
    part = _price_bearing_part(docs)
    c = _client(docs)
    html = c.get("/legal/doc", params={"src": TITLE, "part": part["ref_id"]}).text
    # The page renders EVERY part, and clause 2's own part legitimately shows the price once.
    assert html.count(PRICE) == 1, (
        f"the price sentence appears {html.count(PRICE)} times on the document page: the anchor "
        f"is being rendered as document text")


def test_a_part_with_no_anchor_still_renders_its_own_text():
    """`quote` is None for unanchored parts and for docs split across several index windows;
    the fallback to `chunk.text` must stay."""
    plain = [{"text": "1. Предметом договора является залог товаров в обороте.",
              "kind": "pledge", "ref_id": "z9.pdf#p1.1", "title": "Договор залога № 9", "page": 1}]
    c = _client(plain)
    assert c.post("/legal/buffer/add", data={"doc_id": "z9.pdf#p1.1"}).status_code == 200
    assert "залог товаров в обороте" in c.get("/legal/buffer").text
    assert "залог товаров в обороте" in c.get("/legal/doc", params={"src": "z9.pdf"}).text
