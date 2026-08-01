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


def test_a_price_before_a_period_is_not_a_clause_number():
    """Found in review: "100.50." is shaped like sub-clause 100.50, and this function feeds the
    citation a lawyer reads — «п. 100.50» would point at a clause that does not exist."""
    assert clause_numbers_in("Цена товара 100.50. Доставка в течение 30 дней.") == []
    assert clause_numbers_in("Стоимость 250.99. Клиент согласен.") == []


def test_a_real_clause_after_a_price_is_still_found():
    """The rejection must not swallow the genuine clause that follows."""
    assert clause_numbers_in("Цена 100.50. Клиент согласен. 2. Сроки поставки.") == ["2"]


def test_a_clause_after_a_same_line_colon_is_missed_by_design():
    """Known and accepted: the boundary rule is "starts a sentence", and a colon does not end one.
    Widening it to accept colons would re-admit the price defect in another shape ("Итого: 100.50.
    Далее"). Unreachable in practice — see the pipeline test below."""
    assert clause_numbers_in("Стороны договорились: 1. Товар. 2. Оплата.") == ["2"]


def test_every_clause_is_found_in_the_parts_the_splitter_actually_produces():
    """The guarantee that makes the limitation above harmless: structure_split cuts BEFORE each
    clause opener, so a clause following a colon begins its own part and matches at ^."""
    from service.structure import structure_split
    from tests.test_structure import CLAUSED
    parts = structure_split(CLAUSED, title="c.pdf")
    assert [clause_numbers_in(p) for p in parts] == [
        ["1", "2", "3", "4"], ["5", "6", "7", "8", "9"], ["10", "11", "12", "13", "14"]]
