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


def test_a_dispute_clause_does_not_turn_a_supply_contract_into_a_lawsuit():
    """Measured 2026-08-01: with a scan filename as the title, "иск предъявляется по месту
    нахождения ответчика" — ordinary boilerplate — outranked the document's own heading, and the
    contract vanished from the supply filter."""
    body = ("ДОГОВОР ПОСТАВКИ № 44/2026. 1. Поставщик передаёт товар. "
            "2. Иск предъявляется по месту нахождения ответчика.")
    assert classify("scan_002.pdf", body) == "supply"


def test_an_insurance_clause_does_not_turn_a_supply_contract_into_an_insurance_policy():
    body = ("ДОГОВОР ПОСТАВКИ № 12. 1. Поставщик передаёт товар. "
            "2. Страхование груза в пути осуществляется поставщиком.")
    assert classify("Приложение_3.pdf", body) == "supply"


def test_a_type_marker_behind_a_long_preamble_is_still_found():
    """Multi-page requisites and approval blocks pushed the heading past the old 2000-char window,
    and the document was filed as `other`."""
    preamble = "УТВЕРЖДАЮ. СОГЛАСОВАНО. Реквизиты сторон и банковские данные. " * 60
    assert classify("scan_003.pdf", preamble + "ДОГОВОР ПОСТАВКИ № 7. Поставщик передаёт товар.") == "supply"


def test_the_title_still_wins_over_the_body():
    """A heading is authoritative: a protocol of disagreement ABOUT a supply contract is a
    protocol, not a supply contract."""
    assert classify("ПРОТОКОЛ РАЗНОГЛАСИЙ", "ДОГОВОР ПОСТАВКИ № 44/2026 ...") == "disagreement"


def test_a_rival_keyword_above_the_heading_still_wins_by_design():
    """Accepted limitation, pinned so it is a decision and not a surprise. Earliest-match-wins is
    only as good as the assumption that a document names itself before it discusses anything else;
    front-matter that mentions another document type breaks that. The type is user-editable, which
    is why this is cheaper to accept than to add a third heuristic."""
    body = ("СОГЛАСОВАНО. Настоящая сделка подлежит обязательному уведомлению страховщика. "
            "Страхование ответственности сторон произведено в установленном порядке. "
            "ДОГОВОР ПОСТАВКИ № 7. Поставщик передаёт товар покупателю.")
    assert classify("scan_004.pdf", body) == "insurance"
