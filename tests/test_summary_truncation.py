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


# --------------------------- a clause chip appears only for a VERIFIED citation

def test_a_verified_clause_is_labelled_not_left_as_a_bare_number():
    """_RISK_SYS asks for "с указанием пункта", so a risk line starts with a number. Shown as a
    bare "6." it reads as a list index, and a report citing clauses 6, 8 and 9 looked like a list
    missing items 1-5 and 7 -- a user asked what the numbers meant."""
    html = render_report({"risks": {
        "flags": ["6. Риск случайной гибели переходит к Лизингополучателю.",
                  "8. Лизингодатель вправе изъять предмет во внесудебном порядке."],
        "flag_clauses": {"6. Риск случайной гибели переходит к Лизингополучателю.": "6",
                         "8. Лизингодатель вправе изъять предмет во внесудебном порядке.": "8"}}})
    assert '<span class="cl">п. 6</span>' in html
    assert '<span class="cl">п. 8</span>' in html
    assert "<li>6." not in html, "the clause number is still rendered as a bare list index"


def test_an_unverified_number_gets_no_chip_and_keeps_its_text():
    """The defect this replaces: measured 2026-08-03, GigaChat3.1 numbered its own output list
    1-4 while the wording came from clauses 4, 10, 5 and 9, and the renderer turned those indices
    into four confident, wrong citations. With no verification recorded, no chip is drawn."""
    line = "1. Асимметрия: арендодатель вправе пересматривать плату раз в год."
    html = render_report({"risks": {"flags": [line]}})
    assert 'class="cl"' not in html, "an unverified number was rendered as a clause citation"
    assert "Асимметрия" in html and "1." in html, "the line's own text must survive intact"


def test_a_line_verified_as_None_is_treated_as_unverified():
    line = "1. Асимметрия: арендодатель вправе пересматривать плату раз в год."
    html = render_report({"risks": {"flags": [line], "flag_clauses": {line: None}}})
    assert 'class="cl"' not in html


def test_review_issues_are_verified_the_same_way_as_risks():
    """Both go through one renderer; half a page vouching for its citations is worse than none."""
    line = "7. Дата подписания противоречит дате вступления в силу."
    yes = render_report({"review": {"issues": [line], "issue_clauses": {line: "7"}}})
    no = render_report({"review": {"issues": [line]}})
    assert '<span class="cl">п. 7</span>' in yes
    assert 'class="cl"' not in no


def test_a_risk_without_a_clause_number_is_left_exactly_as_written():
    html = render_report({"risks": {"flags": ["Договор не содержит условия об ответственности."]}})
    assert "Договор не содержит условия об ответственности." in html
    assert 'class="cl"' not in html


def test_verified_text_is_still_escaped_after_the_clause_is_split_off():
    line = "6. Условие <script>alert(1)</script> о залоге."
    html = render_report({"risks": {"flags": [line], "flag_clauses": {line: "6"}}})
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert '<span class="cl">п. 6</span>' in html


# ------------------------------------------------- the verification itself, on real clause text

CONTRACT = "\n".join([
    "ДОГОВОР АРЕНДЫ № 12",
    "1. Арендодатель передаёт нежилое помещение во временное пользование.",
    "2. Размер ежемесячной арендной платы составляет 850000 рублей.",
    "4. Арендодатель вправе пересматривать размер арендной платы не чаще раза в год.",
    "10. Ответственность сторон определяется действующим законодательством.",
])


def test_a_line_quoting_the_clause_it_cites_is_verified():
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(CONTRACT)
    assert verified_clause(
        "4. Арендодатель вправе пересматривать размер арендной платы не чаще раза в год.", b) == "4"


def test_a_list_index_pointing_at_an_unrelated_clause_is_refused():
    """The measured failure: the wording belongs to clause 4, the line calls it 1, and clause 1
    exists — so checking existence alone would have passed it."""
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(CONTRACT)
    assert "1" in b, "the fixture must contain clause 1, or this proves nothing"
    assert verified_clause(
        "1. Арендодатель вправе пересматривать размер арендной платы не чаще раза в год.", b) is None


def test_a_citation_of_a_clause_that_does_not_exist_is_refused():
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(CONTRACT)
    assert verified_clause("7. Какое-то условие про арендную плату и помещение.", b) is None


def test_without_the_document_nothing_is_vouched_for():
    """No text to check against means refuse, not pass through."""
    from integrations.legal.citation import verified_clause
    assert verified_clause("4. Арендодатель вправе пересматривать плату.", {}) is None
    assert verified_clause("4. Арендодатель вправе пересматривать плату.", None) is None


def test_the_measured_threshold_separates_the_two_models_it_was_calibrated_on():
    """0.35 sits inside an empty gap: honest citations scored 0.53-1.00, list indices 0.00-0.14
    across 24 lines from three contracts. Pin both sides so a future tweak cannot silently move
    the boundary into either population."""
    from integrations.legal.citation import CITATION_MATCH_FLOOR
    assert 0.0 < CITATION_MATCH_FLOOR < 0.53


# ---------------------------------- the forms a model actually writes a clause reference in

CITE_FORMS = [
    ("6. Арендодатель вправе пересматривать размер арендной платы раз в год.", "6"),
    ("п. 6. Арендодатель вправе пересматривать размер арендной платы раз в год.", "6"),
    ("п. 6 — Арендодатель вправе пересматривать размер арендной платы раз в год.", "6"),
    ("п. 6 – Арендодатель вправе пересматривать размер арендной платы раз в год.", "6"),
    ("п. 6 - Арендодатель вправе пересматривать размер арендной платы раз в год.", "6"),
    ("п. 6: Арендодатель вправе пересматривать размер арендной платы раз в год.", "6"),
    ("п.6 — Арендодатель вправе пересматривать размер арендной платы раз в год.", "6"),
    ("6) Арендодатель вправе пересматривать размер арендной платы раз в год.", "6"),
]

FORMS_CONTRACT = "\n".join([
    "ДОГОВОР АРЕНДЫ № 12",
    "1. Арендодатель передаёт нежилое помещение во временное пользование.",
    "6. Арендодатель вправе пересматривать размер арендной платы раз в год.",
])


def test_every_form_a_model_writes_a_clause_reference_in_is_recognised():
    """Instructing GigaChat3.1 to use "п. <номер> — <последствие>" made it cite REAL clauses, and
    the verifier reported 0 of 8 correct anyway: the pattern required "." or ")" after the number,
    so "п. 4 — ..." never matched and the citation was never even considered. A working fix looked
    like a failed one. Every separator a model plausibly writes is pinned here."""
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(FORMS_CONTRACT)
    for line, expected in CITE_FORMS:
        assert verified_clause(line, b) == expected, f"not recognised: {line!r}"


def test_the_wider_pattern_still_refuses_a_number_that_is_part_of_the_sentence():
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(FORMS_CONTRACT)
    for line in ("2500000 рублей уплачиваются авансом без обеспечения помещения.",
                 "850000 рублей составляет размер арендной платы помещения.",
                 "Арендодатель вправе пересматривать размер арендной платы раз в год."):
        assert verified_clause(line, b) is None, f"invented a citation for: {line!r}"


def test_the_wider_pattern_still_refuses_a_real_form_pointing_at_the_wrong_clause():
    """Widening what counts as a citation must not widen what counts as a VERIFIED one."""
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(FORMS_CONTRACT)
    assert verified_clause(
        "п. 1 — Арендодатель вправе пересматривать размер арендной платы раз в год.", b) is None


# ------------------------- verification by BEST MATCH, not by an absolute quoting threshold

BEST_CONTRACT = "\n".join([
    "ДОГОВОР АРЕНДЫ № 12",
    "1. Арендодатель передаёт нежилое помещение во временное владение и пользование.",
    "4. Арендодатель вправе пересматривать размер арендной платы не чаще одного раза в год.",
    "8. Арендатор вправе досрочно расторгнуть договор, уведомив за девяносто календарных дней.",
])


def test_a_paraphrased_consequence_still_verifies_against_the_clause_it_cites():
    """The reason the rule changed. _RISK_SYS wants a CONSEQUENCE, not a restatement, so a good
    line paraphrases -- and an absolute word-overlap threshold then rejects a correct citation.
    Measured 2026-08-03: Qwen fell from 9/9 to 2/7 on the explicit prompt purely from paraphrasing,
    and hand-checking showed the clause numbers were right. Scoring by "is this the clause the line
    resembles MOST" recovered it to 5/7 and was never worse anywhere in the matrix."""
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(BEST_CONTRACT)
    assert verified_clause(
        "п. 8 — досрочное расторжение Арендатором возможно лишь при уведомлении за девяносто дней,"
        " что ограничивает нас", b) == "8"


def test_a_list_index_is_still_refused_under_the_new_rule():
    """The defect the verification exists for must stay caught: the wording is clause 4's, the line
    calls it 1, and clause 1 exists."""
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(BEST_CONTRACT)
    assert "1" in b
    assert verified_clause(
        "п. 1 — Арендодатель вправе пересматривать размер арендной платы не чаще раза в год",
        b) is None


def test_a_line_resembling_no_clause_at_all_is_refused():
    """Without a floor, "best match" would always find some clause and vouch for noise."""
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(BEST_CONTRACT)
    assert verified_clause("п. 4 — квантовая хромодинамика глюонной плазмы коллайдера", b) is None


def test_an_exact_quote_of_the_cited_clause_still_verifies():
    from service.structure import clause_bodies
    from integrations.legal.citation import verified_clause
    b = clause_bodies(BEST_CONTRACT)
    assert verified_clause(
        "4. Арендодатель вправе пересматривать размер арендной платы не чаще одного раза в год.",
        b) == "4"
