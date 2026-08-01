"""The buffer behind 'Вставить в проект': a lawyer collects wordings while searching, then
assembles a draft from them."""
from integrations.legal.buffer import FormulationBuffer


def _hit(doc_id="z1.pdf#p2", text="1. Залог товаров в обороте.", nums=("1",)):
    return {"doc_id": doc_id, "title": "Договор залога № 88", "page": 2,
            "clause_nums": list(nums), "text": text, "score": 1.0}


def test_adds_and_lists_in_insertion_order():
    b = FormulationBuffer()
    b.add(_hit(doc_id="a", text="первый"))
    b.add(_hit(doc_id="b", text="второй"))
    assert [i["text"] for i in b.items()] == ["первый", "второй"]


def test_adding_the_same_part_twice_is_idempotent():
    """A lawyer clicking twice must not duplicate a clause in the draft."""
    b = FormulationBuffer()
    b.add(_hit(doc_id="a"))
    b.add(_hit(doc_id="a"))
    assert len(b.items()) == 1


def test_remove_and_clear():
    b = FormulationBuffer()
    b.add(_hit(doc_id="a"))
    b.add(_hit(doc_id="b"))
    b.remove("b")
    assert [i["doc_id"] for i in b.items()] == ["a"]
    b.clear()
    assert b.items() == []


def test_assembled_text_keeps_every_citation():
    """Provenance is the product's core promise: an assembled draft must remain checkable."""
    b = FormulationBuffer()
    b.add(_hit(doc_id="a", text="Залог товаров в обороте."))
    out = b.assemble()
    assert "Залог товаров в обороте." in out
    assert "Договор залога № 88 · стр. 2 · п. 1" in out


def test_assemble_on_an_empty_buffer_returns_empty_string():
    assert FormulationBuffer().assemble() == ""


def test_count_is_exposed_for_the_ui_badge():
    b = FormulationBuffer()
    assert b.count() == 0
    b.add(_hit())
    assert b.count() == 1
