from integrations.legal.contracts import (CONTRACT_FIELDS, build_card, extract_contract,
                                           missing_protections, risk_flags, risk_scan)
from integrations.legal.timeline import build_timeline, parse_date


# ---- P1.6 deterministic risk backbone ----
def test_missing_protections_flags_absent_clauses():
    text = "Заказчик уплачивает неустойку. Договор регулируется законодательством РФ."
    missing = missing_protections(text)
    assert "ответственность сторон" not in missing        # неустойка present
    assert "применимое право" not in missing              # "регулируется законодательством"
    assert "форс-мажор" in missing and "конфиденциальность" in missing
    assert "порядок разрешения споров" in missing


def test_risk_flags_parsed_line_per_risk():
    def fake(s, c, q, m):
        yield "- Односторонний штраф 0.5% в день (п. 5.2)\n• Автопролонгация без уведомления (п. 9)\n\n"
    flags = risk_flags(fake, "текст")
    assert len(flags) == 2 and flags[0].startswith("Односторонний штраф")


def test_risk_scan_combines_model_and_deterministic():
    def fake(s, c, q, m):
        yield "Широкие основания расторжения (п. 11)"
    scan = risk_scan(fake, "текст без защитных оговорок")
    assert scan["flags"] == ["Широкие основания расторжения (п. 11)"]
    assert len(scan["missing_protections"]) == 5           # none present -> all missing


# ---- P1.4/P1.5 card ----
def test_extract_contract_and_card_shape():
    def fake(s, c, q, m):
        yield '{"тип_договора":"поставка","сумма":"1 000 000","стороны":"ООО А и ООО Б"}'
    fields = extract_contract(fake, "договор поставки ...")
    card = build_card(fields, source="postavka.pdf")
    assert card["тип_договора"] == "поставка" and card["source"] == "postavka.pdf"
    assert set(card) == set(CONTRACT_FIELDS) | {"source"}   # stable key set
    assert card["обеспечение"] is None                       # absent field -> None


# ---- P1.5 timeline ----
def test_parse_date_formats():
    assert parse_date("31.12.2026") == (2026, 12, 31)
    assert parse_date("2026-01-05") == (2026, 1, 5)
    assert parse_date("15 марта 2027") == (2027, 3, 15)
    assert parse_date("когда-нибудь") is None


def test_build_timeline_sorts_and_flags_unparsed():
    events = [{"date": "31.12.2026", "label": "истечение"},
              {"date": "05.01.2026", "label": "первый платёж"},
              {"date": None, "label": "уведомление (дата не указана)"}]
    tl = build_timeline(events)
    assert [e["label"] for e in tl][:2] == ["первый платёж", "истечение"]   # chronological
    assert tl[-1]["parsed"] is False                                        # undated goes last
