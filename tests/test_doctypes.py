"""Document types of the holding's legal work. Deterministic rules, no model call: classification
runs on every ingested file and a model pass per document is unaffordable during a bulk seed."""
from integrations.legal.doctypes import DOC_TYPES, classify


def test_recognises_a_supply_contract():
    assert classify("ДОГОВОР ПОСТАВКИ № 44/2026", "") == "supply"


def test_recognises_a_pledge_contract():
    assert classify("ДОГОВОР ЗАЛОГА товаров в обороте", "") == "pledge"


def test_recognises_a_protocol_of_disagreement():
    assert classify("ПРОТОКОЛ РАЗНОГЛАСИЙ к договору поставки", "") == "disagreement"


def test_recognises_a_supplementary_agreement():
    assert classify("ДОПОЛНИТЕЛЬНОЕ СОГЛАШЕНИЕ № 1", "") == "addendum"


def test_recognises_a_claim():
    assert classify("ПРЕТЕНЗИЯ об уплате неустойки", "") == "claim"


def test_recognises_a_credit_agreement():
    assert classify("КРЕДИТНОЕ СОГЛАШЕНИЕ № 19-К", "") == "credit"


def test_recognises_leasing_and_insurance():
    assert classify("ДОГОВОР ЛИЗИНГА оборудования", "") == "leasing"
    assert classify("ДОГОВОР СТРАХОВАНИЯ имущества", "") == "insurance"


def test_falls_back_to_the_body_when_the_title_is_a_filename():
    assert classify("scan_001.pdf", "ПРОТОКОЛ РАЗНОГЛАСИЙ к договору аренды") == "disagreement"


def test_unknown_document_is_labelled_other_not_guessed():
    """A wrong type is worse than no type: it silently filters the document out of searches."""
    assert classify("Записка", "Произвольный текст без признаков вида документа") == "other"


def test_every_type_has_a_russian_label_for_the_ui():
    for key in DOC_TYPES:
        assert DOC_TYPES[key] and isinstance(DOC_TYPES[key], str)


def test_more_specific_type_wins_over_the_generic_one():
    """"Договор залога" contains "договор" — the generic supply rule must not shadow it."""
    assert classify("ДОГОВОР ЗАЛОГА № 5", "") == "pledge"
