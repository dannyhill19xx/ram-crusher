from integrations.legal.report import render_report

_RES = {
    "source": "dogovor.pdf", "pages": 3,
    "card": {"тип_договора": "поставка", "сумма": 12000000, "обеспечение": None,
             "ответственность": {"неустойка": "1%/день"}},
    "risks": {"flags": ["2.2. Односторонняя цена", "5.3. Односторонний отказ"],
              "missing_protections": ["форс-мажор", "конфиденциальность"]},
    "review": {"broken_references": ["7.3"],
               "issues": ["Противоречие 5.1 vs 5.2", "Противоречие 5.1 vs 5.2"]},  # dup
    "summary": "Ключевые моменты.\nСтороны и предмет.",
}


def test_report_contains_all_sections_and_dedups():
    h = render_report(_RES)
    assert "Отчёт по рискам и условиям" in h and "dogovor.pdf" in h
    assert "Односторонняя цена" in h and "п. 7.3" in h        # risk + broken ref
    assert "форс-мажор" in h and "конфиденциальность" in h    # missing chips
    assert h.count("Противоречие 5.1 vs 5.2") == 1            # issues de-duplicated
    assert "не указано" in h                                  # null обеспечение rendered
    assert "неустойка:" in h                                  # nested dict field rendered
    assert "Выжимка по документу" in h                        # summary block present
    assert "window.print()" in h                              # download-PDF / print affordance


def test_report_hides_summary_when_requested_or_empty():
    assert "Выжимка по документу" not in render_report(_RES, show_summary=False)
    assert "Выжимка по документу" not in render_report({**_RES, "summary": ""})


def test_report_escapes_html():
    h = render_report({"card": {"предмет": "<script>x</script>"}, "risks": {}, "review": {}})
    assert "<script>x" not in h and "&lt;script&gt;" in h
