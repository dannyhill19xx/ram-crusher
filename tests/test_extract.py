from service.extract import extract_fields, extract_json


def test_parses_fenced_json_and_constrains_to_requested_keys():
    def fake(s, c, q, m):
        yield '```json\n{"тип":"поставка","сумма":"500000","штраф":null,"лишнее":"x"}\n```'
    out = extract_fields(fake, "текст договора",
                         [("тип", "вид договора"), ("сумма", "цена"), ("штраф", "неустойка"), ("срок", "срок")])
    assert out["тип"] == "поставка" and out["сумма"] == "500000"
    assert out["штраф"] is None and out["срок"] is None          # null + absent -> None
    assert set(out) == {"тип", "сумма", "штраф", "срок"}          # extra key dropped, only requested


def test_handles_prose_and_single_quotes():
    def fake(s, c, q, m):
        yield "Вот результат: {'сторона': 'ООО Ромашка'} — готово"
    assert extract_fields(fake, "t", ["сторона"])["сторона"] == "ООО Ромашка"


def test_malformed_output_returns_all_none():
    def fake(s, c, q, m):
        yield "не удалось извлечь"
    assert extract_fields(fake, "t", ["a", "b"]) == {"a": None, "b": None}


def test_extract_json_balanced_object_amid_noise():
    assert extract_json('preamble {"a": {"b": 1}} trailing')["a"] == {"b": 1}
    assert extract_json("no json here") is None
