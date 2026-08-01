"""Citation rendering. The spec forbids citing a single clause number when a part spans several:
that would state a precision we do not have."""
from integrations.legal.citation import format_citation


def test_single_clause_part_cites_one_number():
    assert format_citation("Договор поставки № 12", 3, ["4"]) == "Договор поставки № 12 · стр. 3 · п. 4"


def test_multi_clause_part_cites_a_range():
    assert format_citation("Договор залога № 88", 2, ["5", "6", "7", "8", "9"]) == \
        "Договор залога № 88 · стр. 2 · п. 5–9"


def test_two_clauses_still_render_as_a_range():
    assert format_citation("Доп. соглашение", 1, ["1", "2"]) == "Доп. соглашение · стр. 1 · п. 1–2"


def test_unnumbered_part_cites_the_page_only():
    assert format_citation("Локальный документ", 7, []) == "Локальный документ · стр. 7"


def test_missing_page_is_omitted_not_faked():
    assert format_citation("Претензия", None, ["2"]) == "Претензия · п. 2"


def test_uses_an_en_dash_not_a_hyphen():
    """Typographic detail the design system cares about; also makes ranges scannable."""
    assert "–" in format_citation("Д", 1, ["1", "5"])
