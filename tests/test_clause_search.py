"""Tests for clause-level search: which clauses a part contains, and the search seam."""
from service.structure import clause_numbers_in


def test_finds_the_clause_numbers_a_part_contains():
    part = ("1. Предметом договора является поставка товара. "
            "2. Стоимость составляет 250000 рублей. "
            "3. Срок поставки — 30 дней.")
    assert clause_numbers_in(part) == ["1", "2", "3"]


def test_ignores_decimals_inside_amounts():
    """"0.15 процента" must not read as clause 0 or 15 — the same trap the splitter avoids."""
    assert clause_numbers_in("4. Неустойка составляет 0.15 процента за день.") == ["4"]


def test_supports_sub_numbered_clauses():
    assert clause_numbers_in("4.1. Оплата в течение 5 дней. 4.2. Приёмка актом.") == ["4.1", "4.2"]


def test_unnumbered_text_has_no_clauses():
    assert clause_numbers_in("Обычный абзац без нумерации.") == []


def test_empty_input_is_empty_list():
    assert clause_numbers_in("") == []
    assert clause_numbers_in(None) == []
