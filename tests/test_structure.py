"""Tests for structure-aware splitting (service/structure.py).

Measured motivation (2026-07-30): on multi-clause RU contracts, cutting on clause boundaries AND
re-attaching a document identity anchor raised the rate at which the answering clause reaches the
prompt from 0.375 to 0.812 at the same token cost. Either half alone is WORSE than the fixed
window (splitting without an anchor scored 0.188), so the tests pin both halves and the
conservative fall-through that keeps unstructured documents on their existing path.
"""
from service import structure
from service.documents import pages_to_docs

# Long enough (>MIN_WORDS = 150) to exercise the PRODUCTION defaults rather than a relaxed
# threshold: a fixture that only splits with hand-tuned limits would not test the shipped path.
CLAUSED = (
    "ДОГОВОР ПОСТАВКИ № 44/2026 г. Москва. "
    "1. Поставщик обязуется передать товар покупателю в согласованном ассортименте и количестве. "
    "2. Стоимость товара составляет 250000 рублей с учётом всех применимых налогов и сборов. "
    "3. Оплата производится в течение 5 банковских дней после подписания акта приёма-передачи. "
    "4. Неустойка за просрочку поставки составляет 0.15 процента за каждый день просрочки товара. "
    "5. Споры по настоящему договору рассматриваются в арбитражном суде города Москвы. "
    "6. Договор вступает в силу с момента подписания уполномоченными представителями сторон. "
    "7. Стороны обязуются сохранять конфиденциальность полученных сведений в течение трёх лет. "
    "8. Приёмка результата оформляется актом в течение десяти рабочих дней с даты поставки. "
    "9. Все изменения к договору действительны только при оформлении в письменном виде сторонами. "
    "10. Стороны освобождаются от ответственности при обстоятельствах непреодолимой силы. "
    "11. Уступка прав по договору третьим лицам допускается с письменного согласия сторон. "
    "12. Договор составлен в двух экземплярах, имеющих одинаковую юридическую силу для сторон. "
    "13. Переписка сторон по электронной почте признаётся юридически значимой для целей договора. "
    "14. К отношениям сторон применяется материальное право Российской Федерации без изъятий."
)


# ------------------------------------------------------------------ clause detection

def test_finds_numbered_clauses():
    assert len(structure.find_clauses(CLAUSED)) >= 6


def test_does_not_split_on_a_decimal_inside_an_amount():
    """A looser pattern would cut "0.15 процента" in half and destroy the very clause a penalty
    question needs."""
    parts = structure.find_clauses(CLAUSED)
    penalty = [p for p in parts if "процента" in p]
    assert len(penalty) == 1
    assert "0.15 процента" in penalty[0]


def test_unnumbered_prose_has_no_clauses():
    prose = "Это обычный текст без нумерации. " * 30
    assert structure.find_clauses(prose) == []


def test_a_short_list_is_not_a_structured_document():
    assert structure.find_clauses("1. раз 2. два") == []      # below MIN_CLAUSES


# ------------------------------------------------------------------ the conservative gate

def test_short_text_is_left_alone():
    assert structure.structure_split("1. раз. 2. два. 3. три. 4. четыре.") is None


def test_unstructured_long_text_is_left_alone():
    assert structure.structure_split("слово " * 400) is None


def test_returns_none_rather_than_a_single_part():
    """None (not a 1-element list) so the caller keeps its existing path byte-for-byte."""
    text = CLAUSED
    assert structure.structure_split(text, max_words=10_000, min_words=1) is None


def test_empty_input_is_left_alone():
    assert structure.structure_split("") is None
    assert structure.structure_split(None) is None


# ------------------------------------------------------------------ splitting + anchoring

def test_splits_a_real_looking_contract_into_several_parts():
    parts = structure.structure_split(CLAUSED, title="contract.pdf", min_words=20, max_words=30)
    assert parts is not None and len(parts) >= 3


def test_every_part_carries_the_document_identity():
    """The measured reason the anchor exists: without it, the penalty clause's chunk no longer
    contains the amount the query uses to select the document, and grounding COLLAPSES (0.188)."""
    parts = structure.structure_split(CLAUSED, title="contract.pdf", min_words=20, max_words=30)
    assert all("250000" in p or "ПОСТАВКИ" in p for p in parts)


def test_identity_is_never_duplicated_in_a_part():
    """Real bug found on the actual contract PDF: comparing a part against the FULL anchor never
    matched (the anchor starts with the title, the part with the body), so the first chunk repeated
    the contract number."""
    parts = structure.structure_split(CLAUSED, title="contract.pdf", min_words=20, max_words=30)
    for p in parts:
        assert p.count("250000") <= 1, p


def test_anchor_disabled_leaves_parts_bare():
    parts = structure.structure_split(CLAUSED, title="contract.pdf", min_words=20, max_words=30,
                                      anchor=False)
    assert parts is not None
    assert not any(p.startswith("contract.pdf") for p in parts)


def test_parts_respect_the_word_target():
    parts = structure.structure_split(CLAUSED, title="c.pdf", min_words=20, max_words=25,
                                      anchor=False)
    # a single clause longer than the target is never split mid-clause, so allow one clause of slack
    assert all(len(p.split()) <= 25 + 25 for p in parts)


def test_no_clause_text_is_lost():
    parts = structure.structure_split(CLAUSED, min_words=20, max_words=30, anchor=False)
    joined = " ".join(parts)
    for needle in ("250000", "5 банковских дней", "0.15 процента", "города Москвы"):
        assert needle in joined, needle


# --------------------------------------------- the retrieval text vs. the quotation (2026-08-01)

def test_the_indexed_half_of_a_pair_is_byte_identical_to_the_old_output():
    """Non-negotiable. Pulling the quotation out must not move one byte of what gets indexed and
    scored — the 0.812 grounding figure in the module docstring is an artefact of THIS string, and
    a change here silently invalidates it."""
    pairs = structure.structure_split_pairs(CLAUSED, title="c.pdf")
    assert [indexed for indexed, _q in pairs] == structure.structure_split(CLAUSED, title="c.pdf")


def test_the_quoted_half_is_the_document_and_nothing_else():
    """No title, no injected identifier: every quoted part occurs word for word in the source."""
    source = " ".join(CLAUSED.split())
    for indexed, quote in structure.structure_split_pairs(CLAUSED, title="c.pdf"):
        assert " ".join(quote.split()) in source, quote
        assert "c.pdf" not in quote
        assert indexed.endswith(quote)          # the anchor is a PREFIX and only a prefix


def test_an_unanchored_split_quotes_itself():
    pairs = structure.structure_split_pairs(CLAUSED, title="c.pdf", min_words=20, max_words=30,
                                            anchor=False)
    assert pairs and all(indexed == quote for indexed, quote in pairs)


# ------------------------------------------------------------------ anchor construction

def test_anchor_prefers_the_sentence_carrying_an_amount():
    head, ident = structure.anchor_parts(CLAUSED, title="contract.pdf")
    assert head == "contract.pdf"
    assert "250000" in ident


def test_anchor_falls_back_to_the_opening_sentence():
    text = "Соглашение о намерениях сторон. Далее следует прочий текст без сумм."
    _head, ident = structure.anchor_parts(text, title="t")
    assert ident.startswith("Соглашение")


def test_anchor_is_length_capped():
    long_ident = "Стоимость 999999 рублей " + "дополнительно " * 50
    _head, ident = structure.anchor_parts(long_ident, title="t", max_words=6)
    assert len(ident.split()) <= 6


def test_build_anchor_handles_a_missing_title():
    assert structure.build_anchor(CLAUSED, title=None).startswith("Стоимость") or \
           "250000" in structure.build_anchor(CLAUSED, title=None)


# ------------------------------------------------------------------ ingestion wiring

def test_pages_to_docs_uses_structure_when_available():
    pages = [{"page": 1, "text": CLAUSED, "approx": False}]
    plain = pages_to_docs(pages, source="c.pdf", chunk_chars=100000)
    smart = pages_to_docs(pages, source="c.pdf", chunk_chars=100000, structure_aware=True)
    assert len(plain) == 1                     # one page, one char-window chunk
    assert len(smart) > len(plain)


def test_pages_to_docs_falls_back_for_unstructured_pages():
    pages = [{"page": 1, "text": "обычный текст " * 200, "approx": False}]
    plain = pages_to_docs(pages, source="c.txt", chunk_chars=500)
    smart = pages_to_docs(pages, source="c.txt", chunk_chars=500, structure_aware=True)
    assert [d["text"] for d in plain] == [d["text"] for d in smart]


def test_structure_aware_keeps_page_provenance_and_ref_ids():
    pages = [{"page": 7, "text": CLAUSED, "approx": False}]
    docs = pages_to_docs(pages, source="c.pdf", chunk_chars=100000, structure_aware=True)
    assert all(d["page"] == 7 for d in docs)
    assert all(d["ref_id"].startswith("c.pdf#p7") for d in docs)
    assert len({d["ref_id"] for d in docs}) == len(docs)      # citations stay distinguishable


def test_pages_to_docs_carries_a_quotation_only_where_it_anchored():
    """The doc dict an existing caller sees must stay byte-identical: the `quote` key exists only
    on parts that actually got an anchor welded onto them."""
    pages = [{"page": 1, "text": CLAUSED, "approx": False}]
    smart = pages_to_docs(pages, source="c.pdf", chunk_chars=100000, structure_aware=True)
    assert smart and all(d["quote"] and d["quote"] != d["text"] for d in smart)
    assert all(d["text"].endswith(d["quote"]) for d in smart)
    plain = pages_to_docs(pages, source="c.pdf", chunk_chars=100000)
    assert all("quote" not in d for d in plain)


def test_an_unstructured_page_gets_no_quotation():
    pages = [{"page": 1, "text": "обычный текст " * 200, "approx": False}]
    docs = pages_to_docs(pages, source="c.txt", chunk_chars=500, structure_aware=True)
    assert docs and all("quote" not in d for d in docs)


def test_structure_aware_is_off_by_default():
    """Default must not change behaviour for existing callers; the legal path opts in."""
    pages = [{"page": 1, "text": CLAUSED, "approx": False}]
    assert len(pages_to_docs(pages, source="c.pdf", chunk_chars=100000)) == 1
