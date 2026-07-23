from integrations.legal.pipeline import analyze_document
from integrations.legal.synth_pairs import gen_pairs


def _fake(system, context, question, max_tokens):
    if "выжимку фрагмента" in question:                       # map
        yield "суть фрагмента про поставку и неустойку"
    elif "Объедини выжимки" in question:                       # reduce
        yield "Ключевые моменты: поставка, неустойка 0.5%, срок 12 мес."
    elif "Верни JSON" in question:                             # field extraction
        yield '{"тип_договора":"поставка","сумма":"1 000 000","срок":"12 месяцев"}'
    elif "рисковые условия" in question:                       # risk flags
        yield "- Односторонний штраф 0.5%/день (п.5.2)\n- Автопролонгация без уведомления (п.9)"
    elif "Сгенерируй вопросы" in question:                     # synth pairs
        yield "Какой размер неустойки?\nКаков срок договора?\nЕсть ли поручительство?"
    else:
        yield ""


def test_analyze_document_end_to_end(tmp_path):
    p = tmp_path / "postavka.txt"
    p.write_text("Договор поставки. Заказчик уплачивает неустойку 0.5% за день просрочки. "
                 "Срок действия 12 месяцев.", encoding="utf-8")
    r = analyze_document(str(p), _fake)
    assert r["source"] == "postavka.txt" and r["pages"] >= 1
    assert r["card"]["тип_договора"] == "поставка" and r["card"]["сумма"] == "1 000 000"
    assert len(r["risks"]["flags"]) == 2                       # LLM-flagged risks
    # deterministic: fors-major / dispute-resolution / confidentiality absent -> flagged missing
    assert "форс-мажор" in r["risks"]["missing_protections"]
    assert "ответственность сторон" not in r["risks"]["missing_protections"]  # неустойка present
    assert r["summary"]
    assert r["basis"] == "full_text"        # small doc -> extract from full text, not lossy summary


def test_analyze_empty_is_safe():
    r = analyze_document([], _fake)
    assert r["card"] is None and r["pages"] == 0 and r["summary"] == ""


def test_gen_pairs_builds_query_ref_pairs():
    docs = [{"text": "Раздел о неустойке и ответственности.", "ref_id": "d.pdf#p2"}]
    pairs = gen_pairs(_fake, docs, per_chunk=3)
    assert len(pairs) == 3 and all(ref == "d.pdf#p2" for _, ref in pairs)
    assert all(q.endswith("?") for q, _ in pairs)
