"""Which text belongs to which numbered clause.

Needed to VERIFY a citation rather than trust it. A model asked for "с указанием пункта" may give
the clause it means, or may simply number its own output list — and the two are indistinguishable
from the number alone. Measured 2026-08-03: GigaChat3.1's risk lines on a lease contract were
labelled п. 1-4 while the wording actually came from clauses 4, 10, 5 and 9. Every citation was
wrong, and existence alone would not have caught it, because clauses 1-4 do exist in that
contract. The only way to tell is to compare the line against the clause it names.

Line-start matching (service/review.py's `_DEF`) is not enough here: extracted PDF text runs
clauses together inside a paragraph, which is exactly where citations are shown.
"""
from service.structure import clause_bodies

CONTRACT = (
    "ДОГОВОР АРЕНДЫ № 12\n"
    "1. Арендодатель передаёт, а Арендатор принимает во временное владение нежилое помещение.\n"
    "2. Размер ежемесячной арендной платы составляет 850000 рублей.\n"
    "4. Арендодатель вправе пересматривать размер арендной платы не чаще одного раза в год.\n"
    "10. Ответственность сторон определяется в соответствии с законодательством.\n")

# The same content as a PDF extractor delivers it: one paragraph, clauses separated by sentences.
FLOWED = ("ДОГОВОР АРЕНДЫ № 12. 1. Арендодатель передаёт помещение. 2. Арендная плата составляет "
          "850000 рублей. 4. Арендодатель вправе пересматривать плату раз в год. "
          "10. Ответственность сторон по закону.")


def test_each_clause_maps_to_its_own_text():
    b = clause_bodies(CONTRACT)
    assert set(b) == {"1", "2", "4", "10"}
    assert "нежилое помещение" in b["1"]
    assert "850000" in b["2"]
    assert "не чаще одного раза в год" in b["4"]
    assert "законодательством" in b["10"]


def test_a_clause_body_stops_at_the_next_clause():
    b = clause_bodies(CONTRACT)
    assert "850000" not in b["1"], "clause 1 swallowed clause 2"
    assert "пересматривать" not in b["2"], "clause 2 swallowed clause 4"


def test_it_works_on_flowed_text_the_way_a_pdf_extractor_delivers_it():
    """The citation path runs on extracted PDF text, where clauses do not start lines."""
    b = clause_bodies(FLOWED)
    assert set(b) >= {"1", "2", "4", "10"}
    assert "850000" in b["2"] and "раз в год" in b["4"]


def test_numbering_gaps_are_preserved_not_renumbered():
    """The document jumps 2 -> 4 -> 10. Those are the numbers a citation must use."""
    assert "3" not in clause_bodies(CONTRACT)
    assert "5" not in clause_bodies(CONTRACT)


def test_a_price_inside_a_sentence_is_not_a_clause():
    """The trap the splitter already avoids: "Цена 100.50." must not become clause 100."""
    b = clause_bodies("1. Товар поставляется партиями. Цена 100.50. Оплата в течение 5 дней.")
    assert set(b) == {"1"}


def test_sub_numbered_clauses_are_kept_separate():
    b = clause_bodies("4.1. Оплата в течение пяти дней. 4.2. Приёмка оформляется актом.")
    assert set(b) == {"4.1", "4.2"}
    assert "Приёмка" not in b["4.1"]


def test_unnumbered_or_empty_text_yields_nothing():
    assert clause_bodies("Обычный абзац без нумерации.") == {}
    assert clause_bodies("") == {}
    assert clause_bodies(None) == {}


def test_a_repeated_number_keeps_the_first_occurrence():
    """An annex restarts numbering. The first definition is the one a reader reaches first;
    guessing between them would be inventing precision we do not have."""
    b = clause_bodies("1. Основной предмет договора. 2. Стоимость. "
                      "ПРИЛОЖЕНИЕ. 1. Спецификация оборудования.")
    assert "Основной предмет" in b["1"]
