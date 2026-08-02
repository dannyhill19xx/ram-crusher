"""The buffer behind 'Вставить в проект': a lawyer collects wordings while searching, then
assembles a draft from them."""
import threading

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


def test_re_adding_a_part_brings_the_corrected_text():
    """After a re-index the same doc_id may carry corrected wording. Keeping the stale copy would
    leave the draft asserting text the cited source no longer contains — a false citation."""
    b = FormulationBuffer()
    b.add(_hit(doc_id="a", text="с опечаткой"))
    b.add(_hit(doc_id="a", text="исправленный текст"))
    assert b.count() == 1
    assert b.items()[0]["text"] == "исправленный текст"


def test_re_adding_keeps_the_original_position():
    b = FormulationBuffer()
    b.add(_hit(doc_id="a", text="первый"))
    b.add(_hit(doc_id="b", text="второй"))
    b.add(_hit(doc_id="a", text="первый исправленный"))
    assert [i["doc_id"] for i in b.items()] == ["a", "b"]


def test_a_formulation_without_identity_or_text_is_refused():
    """Two parts with doc_id=None collapsed into one entry and the second vanished from the draft;
    a missing `text` crashed later inside assemble(). Both now fail where they enter."""
    import pytest
    b = FormulationBuffer()
    with pytest.raises(ValueError):
        b.add({"doc_id": None, "text": "текст"})
    with pytest.raises(ValueError):
        b.add({"doc_id": "a", "text": "   "})
    assert b.count() == 0


# --- Defect 2 (buffer half): what enters the SHARED buffer must be renderable ---------------------

def test_a_codepoint_that_cannot_be_written_to_a_docx_is_neutralised_on_entry():
    """A NUL out of a UTF-16 .txt read as UTF-8 used to sit in the shared buffer until someone
    bisected it by hand: every export 500'd, and the buffer page rendered it invisibly. Cleaning
    at the door means every consumer downstream — the page, assemble(), the export, and the
    filename hash in webapp.py — is safe by construction rather than one at a time."""
    b = FormulationBuffer()
    b.add(_hit(doc_id="a", text="Предметом\x00 договора"))
    assert b.items()[0]["text"] == "Предметом� договора"
    assert "\x00" not in b.assemble()


def test_the_number_of_altered_characters_is_recorded_on_the_item():
    """A count the UI can show. Silently changing a quotation the product sells as verbatim is the
    part that must not be possible."""
    b = FormulationBuffer()
    b.add(_hit(doc_id="a", text="\x0bа\x01б\ud800в"))
    assert b.items()[0]["text_replacements"] == 3


def test_untouched_text_is_marked_as_untouched():
    b = FormulationBuffer()
    b.add(_hit(doc_id="a", text="Обычная формулировка договора."))
    assert b.items()[0]["text_replacements"] == 0
    assert b.items()[0]["text"] == "Обычная формулировка договора."


def test_the_assembled_draft_can_always_be_encoded():
    """webapp.py hashes `assemble().encode('utf-8')` for the download filename; a lone surrogate
    raised UnicodeEncodeError there even after the .docx itself was fixed."""
    b = FormulationBuffer()
    b.add(_hit(doc_id="a", text="текст\ud800"))
    b.assemble().encode("utf-8")                       # must not raise


# --- Defect 3: the shared buffer had no lock ------------------------------------------------------
#
# Reproduced 2026-08-01: all buffer routes are sync `def`, so Starlette runs them in the
# threadpool (the reviewer saw 5 handlers inside the export route at once). `assemble()` iterated
# `self._items.values()` in a Python loop with no lock; racing it against add/remove at the object
# level raised `RuntimeError: dictionary changed size during iteration` in 0.2-0.4 s, every run.

def _race(rounds, workers=2):
    """Assemble `rounds` times while `workers` threads add and remove. Returns the exceptions the
    readers saw. Sized from the measured red run: the unlocked buffer failed inside ~100 rounds."""
    b = FormulationBuffer()
    for i in range(120):
        b.add(_hit(doc_id=f"d{i}", text=f"Формулировка номер {i} " * 5))
    errors, stop = [], threading.Event()

    def churn(k):
        i = 0
        while not stop.is_set():
            try:
                b.add(_hit(doc_id=f"x{k}-{i % 30}", text="новая формулировка"))
                b.remove(f"x{k}-{i % 30}")
            except Exception as ex:                    # a writer racing a writer counts too
                errors.append(f"{type(ex).__name__}: {ex}")
                stop.set()
                return
            i += 1

    def read():
        try:
            for _ in range(rounds):
                b.assemble()
                b.items()
                b.count()
        except Exception as ex:
            errors.append(f"{type(ex).__name__}: {ex}")
        finally:
            stop.set()

    threads = [threading.Thread(target=churn, args=(k,)) for k in range(workers)]
    threads.append(threading.Thread(target=read))
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    return errors


def test_assembling_while_the_team_edits_the_shared_buffer_does_not_blow_up():
    """The buffer is shared by the whole team and the export route is not the only reader. Verified
    red before the lock: RuntimeError('dictionary changed size during iteration') on 5/5 runs."""
    assert _race(600) == []


def test_a_snapshot_gives_one_consistent_view_of_count_and_text():
    """`buffer_export` in webapp.py calls assemble() twice — once for the content, once to build
    the filename hash — so the name can describe a different buffer state than the file it names.
    That route is not this module's to change, but the buffer must be able to hand out count and
    text from a single locked read so the fix is available."""
    b = FormulationBuffer()
    b.add(_hit(doc_id="a", text="первый"))
    b.add(_hit(doc_id="b", text="второй"))
    count, text = b.snapshot()
    assert count == 2 and "первый" in text and "второй" in text


def test_the_snapshot_is_atomic_under_concurrent_edits():
    b = FormulationBuffer()
    for i in range(80):
        b.add(_hit(doc_id=f"d{i}", text=f"пункт {i}"))
    bad, stop = [], threading.Event()

    def churn():
        i = 0
        while not stop.is_set():
            b.add(_hit(doc_id=f"x{i % 20}", text="временная"))
            b.remove(f"x{i % 20}")
            i += 1

    t = threading.Thread(target=churn)
    t.start()
    try:
        for _ in range(400):
            count, text = b.snapshot()
            blocks = [x for x in text.split("\n\n") if x.strip()]
            if len(blocks) != count:
                bad.append((count, len(blocks)))
    finally:
        stop.set()
        t.join(timeout=30)
    assert bad == [], f"count and text disagreed {len(bad)} times, e.g. {bad[:3]}"
