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


def test_a_clause_that_does_not_start_a_sentence_is_still_found():
    """Was `test_a_clause_after_a_same_line_colon_is_missed_by_design`, asserting ["2"].

    That limitation was accepted on the grounds that widening the rule would re-admit the price
    defect in another shape ("Итого: 100.50. Далее"). It no longer holds: the sentence-boundary
    guard now applies to the SUB-NUMBERED form only, and a price mid-sentence always has a
    fractional part, so both shapes can be told apart. Keeping the old behaviour was not free —
    the SAME rule dropped clause 1 of every document whose heading line has no trailing period,
    which is what a real extracted PDF looks like (tests/test_citation_truth.py).
    """
    assert clause_numbers_in("Стороны договорились: 1. Товар. 2. Оплата.") == ["1", "2"]
    assert clause_numbers_in("Итого: 100.50. Далее следует расчёт.") == []


def test_a_three_digit_integer_ending_a_sentence_reads_as_a_clause():
    """The accepted residue of the widening, pinned so it is a decision and not a surprise: a bare
    1-3 digit number immediately followed by ". " mid-sentence cannot be told from a clause opener
    without parsing Russian. A four-digit amount is safe (the pattern caps at three digits and
    refuses to start inside a number), and amounts in these documents carry a unit ("250000
    рублей"), so the shape below is rare — unlike the heading shape it buys, which is universal."""
    assert clause_numbers_in("Начислено 100. Далее расчёт.") == ["100"]
    assert clause_numbers_in("Начислено 5000. Далее расчёт.") == []


def test_every_clause_is_found_in_the_parts_the_splitter_actually_produces():
    """The guarantee that makes the limitation above harmless: structure_split cuts BEFORE each
    clause opener, so a clause following a colon begins its own part and matches at ^."""
    from service.structure import structure_split
    from tests.test_structure import CLAUSED
    parts = structure_split(CLAUSED, title="c.pdf")
    assert [clause_numbers_in(p) for p in parts] == [
        ["1", "2", "3", "4"], ["5", "6", "7", "8", "9"], ["10", "11", "12", "13", "14"]]


def test_a_part_whose_text_starts_at_clause_one_cites_clause_one():
    """Regression: an anchored part reads 'scan_002.pdf 1. Предметом...'. Without a terminator
    after the anchor, clause 1 does not start a sentence and vanished from the citation — the body
    showed clause 1 while the citation said «п. 2-4». Realistic input: any continuation page of a
    multi-page scan begins directly with a clause."""
    from service.structure import structure_split
    t = ("1. Предметом договора является поставка товара партиями по заявкам покупателя. "
         "2. Стоимость работ составляет 250000 рублей с учётом всех налогов и сборов. "
         "3. Оплата производится в течение пяти банковских дней после подписания акта. "
         "4. Неустойка за просрочку составляет ноль целых пятнадцать сотых процента. "
         "5. Споры рассматриваются в арбитражном суде города Москвы по месту нахождения. "
         # 20 reps (not the originally-sketched 12): the clause text alone is 54 words, and
         # structure_split requires >= MIN_WORDS(150) before it will split at all -- at 12 reps
         # (114 words total) the function returns None before ever reaching the anchor logic
         # under test, and parts[0] below would raise instead of demonstrating the regression.
         + "Стороны подтверждают наличие необходимой правоспособности. " * 20)
    parts = structure_split(t, title="scan_002.pdf")
    assert clause_numbers_in(parts[0])[0] == "1"


from service.rag import build_index, search_clauses


def _store(docs):
    # build_index, not a bare ContextStore: production always supplies the RU stemmer, and
    # without it BM25 is exact-match only, so "просрочка" cannot reach "просрочкой".
    return build_index(docs, chunk_tokens=1000, overlap=0)


DOCS = [
    {"text": "1. Предметом договора является залог товаров в обороте. "
             "2. Стоимость предмета залога 45000000 рублей.",
     "kind": "contract", "ref_id": "z1.pdf#p2", "title": "Договор залога № 88", "page": 2},
    {"text": "1. Поставщик передаёт товар. 2. Неустойка 0.15 процента за день просрочки.",
     "kind": "contract", "ref_id": "p1.pdf#p5", "title": "Договор поставки № 12", "page": 5},
]


def test_returns_parts_with_coordinates_not_prompt_text():
    hits = search_clauses(_store(DOCS), "залог товаров в обороте", k=5)
    assert hits, "expected at least one hit"
    top = hits[0]
    assert top["doc_id"] == "z1.pdf#p2"
    assert top["title"] == "Договор залога № 88"
    assert top["page"] == 2
    assert top["clause_nums"] == ["1", "2"]
    assert "залог товаров в обороте" in top["text"]
    assert top["score"] > 0


def test_orders_by_relevance():
    hits = search_clauses(_store(DOCS), "неустойка просрочка", k=5)
    assert hits[0]["doc_id"] == "p1.pdf#p5"


def test_respects_k():
    assert len(search_clauses(_store(DOCS), "договор", k=1)) <= 1


def test_zero_score_hits_are_dropped_so_the_ui_can_show_nothing():
    """An empty result list is the honest answer to a query the archive cannot serve."""
    assert search_clauses(_store(DOCS), "квантовая хромодинамика", k=5) == []


def test_kind_filter_narrows_results():
    docs = DOCS + [{"text": "1. Настоящая претензия направлена в связи с просрочкой.",
                    "kind": "claim", "ref_id": "c1.pdf#p1", "title": "Претензия", "page": 1}]
    hits = search_clauses(_store(docs), "просрочка", k=5, kinds=["claim"])
    assert hits and all(h["kind"] == "claim" for h in hits)


def test_domain_filter_narrows_results():
    # Query is "неустойка", not "договор": DOCS[1]'s indexed TEXT never contains "договор" or a
    # stem of it (only its unindexed `title` does) -- "договор" would score 0 against domain B
    # regardless of the filter, which would make this a false negative for the wrong reason.
    docs = [dict(DOCS[0], domain_id="A"), dict(DOCS[1], domain_id="B")]
    hits = search_clauses(_store(docs), "неустойка", k=5, domain=["B"])
    assert hits and all(h["doc_id"] == "p1.pdf#p5" for h in hits)
