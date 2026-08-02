"""A summary that ran out of budget must say so.

Observed 2026-08-02 by a user on the running appliance: the report showed

    7. Подрядчик может привлекать субподрядчиков только с согласия Заказчика.
    8. Зак

and said nothing. The generation had stopped on `max_map_tokens`, not because it had finished.
Measured across the four analyses stored at the time: two ended mid-word, both counting exactly
the map ceiling in the model's own tokens, while one that finished by itself counted 215 of 256.

Presenting a cut-off summary as the document's summary is the same class of defect as a citation
naming a clause the text does not contain: the product's claim is that its output can be checked,
and silence about truncation removes the reader's ability to check.

The detector never guesses. Without a token counter `truncated` stays False and nothing is
claimed — inventing a truncation that did not happen would be the same failure inverted.
"""
from integrations.legal.report import render_report
from service.summarize import map_reduce_summarize

DOC = [{"text": "1. Предметом договора является поставка. 2. Стоимость 250000 рублей.", "page": 1}]


def _words(n):
    """A stand-in tokenizer: one token per whitespace word. Exact and inspectable."""
    return lambda t: len(t.split())


def _model(words):
    def fn(system, context, question, max_tokens=None):
        yield " ".join(f"слово{i}" for i in range(words))
    return fn


def test_a_summary_that_stops_on_its_ceiling_is_reported_as_truncated():
    out = map_reduce_summarize(DOC, _model(40), max_map_tokens=40, count_tokens=_words(0))
    assert out["truncated"] is True, (
        "a generation that landed exactly on its token ceiling was reported as complete")


def test_a_summary_that_finishes_early_is_not_reported_as_truncated():
    out = map_reduce_summarize(DOC, _model(12), max_map_tokens=40, count_tokens=_words(0))
    assert out["truncated"] is False, "a short, finished summary was flagged as cut off"


def test_without_a_token_counter_nothing_is_claimed():
    """The appliance must never guess at truncation: no counter, no claim, old behaviour intact."""
    out = map_reduce_summarize(DOC, _model(40), max_map_tokens=40)
    assert out["truncated"] is False
    assert out["summary"], "dropping the claim must not drop the summary"


def test_a_broken_token_counter_does_not_fabricate_a_warning():
    def explodes(_):
        raise RuntimeError("токенизатор недоступен")
    out = map_reduce_summarize(DOC, _model(40), max_map_tokens=40, count_tokens=explodes)
    assert out["truncated"] is False
    assert out["summary"]


def test_the_report_tells_the_reader_the_summary_was_cut():
    html = render_report({"summary": "1. Предмет. 2. Зак", "summary_truncated": True})
    assert "оборвана" in html, "the page showed a cut-off summary with no indication"
    assert "сверьтесь с оригиналом" in html


def test_an_intact_summary_carries_no_warning():
    html = render_report({"summary": "1. Предмет договора. 2. Стоимость.", "summary_truncated": False})
    assert "оборвана" not in html
    html_absent = render_report({"summary": "1. Предмет договора."})
    assert "оборвана" not in html_absent, "a result without the key must not warn"


# --------------------------------------------------------------- the model writes Markdown bold

def test_markdown_bold_from_the_model_is_rendered_not_printed():
    """The model emits '**Стороны:**' as a section heading; the page printed the asterisks."""
    html = render_report({"summary": "**Стороны:**\n- Подрядчик"})
    assert "<b>Стороны:</b>" in html
    assert "**" not in html


def test_document_markup_is_still_escaped():
    """Converting bold must not turn the summary into a hole for untrusted document text."""
    html = render_report({"summary": "**Условие** <script>alert(1)</script>"})
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "<b>Условие</b>" in html


def test_a_lone_pair_of_asterisks_cannot_swallow_the_summary():
    html = render_report({"summary": "**Стороны:** остальное **Предмет:** ещё"})
    assert "<b>Стороны:</b>" in html and "<b>Предмет:</b>" in html
    assert "остальное" in html and "ещё" in html


def test_the_exported_docx_carries_the_truncation_warning():
    """The .docx outlives the screen and gets forwarded; the caveat must travel with it."""
    import io

    from docx import Document

    from integrations.legal.docx_export import build_docx

    data = build_docx({"source": "c.pdf", "pages": 1, "card": {}, "risks": {},
                       "summary": "1. Предмет. 2. Зак", "summary_truncated": True})
    text = "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    assert "оборвана" in text and "сверьтесь с оригиналом" in text


def test_an_intact_summary_exports_without_a_warning():
    import io

    from docx import Document

    from integrations.legal.docx_export import build_docx

    data = build_docx({"source": "c.pdf", "pages": 1, "card": {}, "risks": {},
                       "summary": "1. Предмет договора. 2. Стоимость."})
    text = "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    assert "оборвана" not in text


# ------------------------------------------- a risk line opens with a CLAUSE, not a list index

def test_the_clause_a_risk_refers_to_is_labelled_not_left_as_a_bare_number():
    """_RISK_SYS asks for "с указанием пункта", so a risk line starts with the clause number. Shown
    as a bare "6." it reads as a list index, and a report citing clauses 6, 8 and 9 looked like a
    numbered list missing items 1-5 and 7 -- a user asked what the numbers meant."""
    html = render_report({"risks": {"flags": [
        "6. Риск случайной гибели переходит к Лизингополучателю.",
        "8. Лизингодатель вправе изъять предмет во внесудебном порядке."]}})
    assert '<span class="cl">п. 6</span>' in html
    assert '<span class="cl">п. 8</span>' in html
    assert "<li>6." not in html, "the clause number is still rendered as a bare list index"


def test_a_risk_without_a_clause_number_is_left_exactly_as_written():
    """No clause reference must ever be invented for a line that did not carry one."""
    html = render_report({"risks": {"flags": ["Договор не содержит условия об ответственности."]}})
    assert "Договор не содержит условия об ответственности." in html
    assert 'class="cl"' not in html


def test_sub_numbered_and_parenthesised_clause_forms_are_recognised():
    html = render_report({"risks": {"flags": ["4.1) Неустойка начисляется без ограничения."]}})
    assert '<span class="cl">п. 4.1</span>' in html


def test_an_already_labelled_clause_is_not_doubled():
    html = render_report({"risks": {"flags": ["п. 7. Автопролонгация без уведомления."]}})
    assert '<span class="cl">п. 7</span>' in html
    assert "п. п. 7" not in html


def test_a_number_that_is_part_of_the_sentence_is_not_mistaken_for_a_clause():
    """"2500000 рублей..." must not become "п. 2500000"; the pattern is anchored and bounded."""
    html = render_report({"risks": {"flags": ["2500000 рублей уплачиваются авансом без обеспечения."]}})
    assert 'class="cl"' not in html
    assert "2500000 рублей" in html


def test_risk_text_is_still_escaped_after_the_clause_is_split_off():
    html = render_report({"risks": {"flags": ["6. Условие <script>alert(1)</script> о залоге."]}})
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
