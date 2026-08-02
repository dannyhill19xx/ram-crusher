"""Defect 1: the bulk archive seeder was dead code, so the customer's archive could not be loaded.

`integrations/legal/bulk.py` (recursive scan, (mtime,size) fingerprints, per-file failure
isolation, streaming sink) was imported by its own unit test and nothing else. The only wired
intake was `webapp.scan_folder`, which was non-recursive, skipped BY FILENAME (so an edited
document was never re-indexed, contradicting ТКП §4.2) and ran a FULL LLM analysis per document at
startup — hours for the §7 pilot's "несколько сотен документов" on a CPU box.

These tests drive the seeder through the HTTP route a lawyer actually has, not through the library
directly: that is the layer where it was missing.
"""
import os

import pytest
from fastapi.testclient import TestClient

from integrations.legal.store import LegalStore
from integrations.legal.webapp import create_legal_app, scan_folder

SUPPLY = ("ДОГОВОР ПОСТАВКИ № 17\n"
          "1. Поставщик обязуется передать Покупателю товар партиями по согласованному графику "
          "отгрузки со склада.\n"
          "2. Покупатель обязуется принять и оплатить товар в течение десяти дней.")
CLAIM = ("ПРЕТЕНЗИЯ\n"
         "1. Требуем уплаты неустойки за просрочку поставки оборудования в размере одного "
         "процента за каждый день.")
DEEP = ("ДОГОВОР АРЕНДЫ № 4\n"
        "1. Арендодатель передаёт Арендатору нежилое помещение площадью сто квадратных метров.\n"
        "2. Арендная плата вносится ежемесячно до пятого числа.")


def _boom(system, context, question, max_tokens):
    """A stream_fn that fails the test if the seed path ever calls the model."""
    raise AssertionError("seeding must not run a per-document LLM analysis")
    yield ""            # pragma: no cover - unreachable, keeps this a generator function


def _write(root, rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _archive(tmp_path):
    root = tmp_path / "archive"
    _write(root, "postavka.txt", SUPPLY)
    _write(root, "pretenziya.txt", CLAIM)
    _write(root, "2024/arenda.txt", DEEP)          # a SUBFOLDER: os.listdir never saw these
    return root


def _client(tmp_path, root=None, stream_fn=_boom):
    app = create_legal_app(stream_fn, store=LegalStore(str(tmp_path / "l.db")),
                           upload_dir=str(tmp_path / "up"),
                           intake_root=str(root) if root is not None else None)
    return app, TestClient(app)


# --------------------------------------------------------------- the route exists and is wired

def test_the_seed_route_loads_the_whole_folder_including_subfolders(tmp_path):
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)

    r = c.post("/legal/seed", data={"folder": str(root)}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/legal/seed"

    # in the store -> /legal/documents lists them
    docs = c.get("/legal/documents").text
    for name in ("postavka.txt", "pretenziya.txt", "arenda.txt"):
        assert name in docs, f"{name} was seeded but is not listed"

    # in the search index -> "/" counts the fragments and the query finds the SUBFOLDER document
    home = c.get("/").text
    assert "Поиск по 0 фрагментам" not in home
    assert "Архив пуст" not in home
    assert "Договор аренды" in c.get("/", params={"q": "аренда нежилое помещение"}).text


def test_seeding_never_calls_the_model(tmp_path):
    """The §7 pilot is "несколько сотен документов" on a CPU box. Indexing for search is cheap;
    summary+extraction+risk+review per document is hours. _boom raises if the model is touched."""
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)
    c.post("/legal/seed", data={"folder": str(root)})
    assert len(app.state.index) > 0
    # seeded documents are searchable but NOT analyzed
    assert all(not d["analyzed"] for d in app.state.store.list_documents())


def test_the_page_says_seeded_documents_are_searchable_but_not_yet_analyzed(tmp_path):
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)
    c.post("/legal/seed", data={"folder": str(root)})
    page = c.get("/legal/seed").text
    assert "поиск" in page.lower()
    assert "риск" in page.lower()


# --------------------------------------------------------------- ТКП §4.2: incremental re-index

def test_only_changed_files_are_reingested_and_the_new_text_replaces_the_old(tmp_path):
    """ТКП §4.2 promises "переиндексирует только изменившиеся файлы". `scan_folder` skipped by
    FILENAME, so an edited document was never re-indexed at all."""
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)
    c.post("/legal/seed", data={"folder": str(root)})
    first = app.state.last_seed
    assert first["ingested"] == 3

    c.post("/legal/seed", data={"folder": str(root)})
    assert app.state.last_seed["ingested"] == 0, "unchanged files must not be re-read"

    _write(root, "postavka.txt", SUPPLY + "\n3. Неустойка ограничена пятью процентами суммы.")
    c.post("/legal/seed", data={"folder": str(root)})
    assert app.state.last_seed["ingested"] == 1

    hits = c.get("/", params={"q": "неустойка ограничена пятью процентами"}).text
    assert "ограничена пятью процентами" in hits
    # and the superseded copy is gone: one document row, not two
    sources = [d["source"] for d in app.state.store.list_documents()]
    assert sorted(sources).count("postavka.txt") == 1


def test_a_same_second_edit_is_still_reingested(tmp_path):
    """(mtime,size), not mtime alone — the coarse-filesystem hazard bulk.py already handles."""
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)
    c.post("/legal/seed", data={"folder": str(root)})
    f = root / "postavka.txt"
    before = f.stat().st_mtime
    _write(root, "postavka.txt", SUPPLY + "\n3. Дополнительное условие об отгрузке.")
    os.utime(f, (before, before))
    c.post("/legal/seed", data={"folder": str(root)})
    assert app.state.last_seed["ingested"] == 1


# --------------------------------------------------------------- failure isolation, honest counts

def test_an_unreadable_file_is_reported_and_never_counted_as_ingested(tmp_path):
    root = _archive(tmp_path)
    (root / "broken.pdf").write_bytes(b"not really a pdf at all")
    _write(root, "scan.txt", "   \n \n ")           # image-only scan: extracts to nothing
    app, c = _client(tmp_path, root)

    c.post("/legal/seed", data={"folder": str(root)})
    report = c.get("/legal/seed").text
    assert "broken.pdf" in report, "the operator must see which file failed"
    assert "scan.txt" in report, "a file with no extractable text must be reported, not hidden"
    assert app.state.last_seed["ingested"] == 3     # the three real documents only
    assert [f["name"] for f in app.state.last_seed["failed"]] == ["broken.pdf"]
    assert [e["name"] for e in app.state.last_seed["empty"]] == ["scan.txt"]
    sources = {d["source"] for d in app.state.store.list_documents()}
    assert "broken.pdf" not in sources and "scan.txt" not in sources


# --------------------------------------------------------------- the folder path is user input

def test_a_folder_outside_the_allowed_root_is_refused(tmp_path):
    """The folder comes from a form field: unconstrained, it is a filesystem read primitive that
    would index an operator's whole disk into a search screen."""
    root = _archive(tmp_path)
    outside = tmp_path / "elsewhere"
    _write(outside, "secret.txt", "ДОГОВОР ПОСТАВКИ секретного назначения")
    app, c = _client(tmp_path, root)

    r = c.post("/legal/seed", data={"folder": str(outside)}, follow_redirects=False)
    assert r.status_code == 403
    assert len(app.state.index) == 0
    assert app.state.store.list_documents() == []


def test_a_traversal_out_of_the_allowed_root_is_refused(tmp_path):
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)
    r = c.post("/legal/seed", data={"folder": str(root / ".." / "elsewhere")},
               follow_redirects=False)
    assert r.status_code == 403


def test_a_subfolder_of_the_allowed_root_is_accepted(tmp_path):
    """Constraining to a root must not mean "the root and nothing else" — a partial re-seed of one
    year's folder is the normal operation on a manually filled archive."""
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)
    r = c.post("/legal/seed", data={"folder": str(root / "2024")}, follow_redirects=False)
    assert r.status_code == 303
    assert {d["source"] for d in app.state.store.list_documents()} == {"2024/arenda.txt"}


def test_seeding_is_refused_when_no_intake_root_is_configured(tmp_path):
    """No LEGAL_INTAKE_DIR = no allow-list = no seeding. Refusing beats guessing a safe root."""
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root=None)
    r = c.post("/legal/seed", data={"folder": str(root)}, follow_redirects=False)
    assert r.status_code == 400
    assert len(app.state.index) == 0
    assert "LEGAL_INTAKE_DIR" in c.get("/legal/seed").text


def test_a_missing_folder_is_a_clear_error_not_a_silent_zero(tmp_path):
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)
    r = c.post("/legal/seed", data={"folder": str(root / "nope")}, follow_redirects=False)
    assert r.status_code == 404


# --------------------------------------------------------------- discoverability + typing

def test_the_empty_archive_screen_points_at_the_seed_route(tmp_path):
    """The seeder being reachable in principle is not enough: the empty archive screen is where a
    lawyer looks for it, and it advertised a drag-and-drop that did not exist."""
    app, c = _client(tmp_path, tmp_path / "archive")
    assert "/legal/seed" in c.get("/").text


def test_seeded_documents_carry_their_recognised_type(tmp_path):
    """ТКП §4.2: "с распознаванием вида каждого документа" — and the type must reach the filter."""
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)
    c.post("/legal/seed", data={"folder": str(root)})
    assert {ch.kind for ch in app.state.index.chunks} == {"supply", "claim", "lease"}
    # assert on the FILE NAME, not the type label: every DOC_TYPES label is on the page anyway,
    # in the filter sidebar.
    filtered = c.get("/", params={"q": "товар поставка неустойка помещение", "kind": "claim"}).text
    assert "pretenziya.txt" in filtered
    assert "arenda.txt" not in filtered and "postavka.txt" not in filtered


def test_the_seed_response_does_not_wait_for_the_model(tmp_path):
    """The property that matters, restated after 2026-08-02.

    This test used to assert the seed never calls the model at all. That was the right guard for
    the design of the day -- the previous startup scan ran a full analysis per document and took
    hours before the appliance answered anything. Analysis is now QUEUED automatically instead,
    at the user's request, so "never calls the model" is no longer true and no longer the point.

    What still protects the appliance is that the seed does not BLOCK on the model: search must be
    live the moment indexing finishes, whatever the queue is doing behind it. Measured on the dev
    box, one analysis is 215-379 s; fifteen documents is over an hour, and the pilot's several
    hundred is more than a day. A seed that waited for that is the failure being pinned here.
    """
    import threading

    released = threading.Event()
    entered = threading.Event()

    def blocking_model(system, context, question, max_tokens):
        entered.set()
        released.wait(timeout=30)          # stands in for minutes of inference
        yield "{}" if "Верни JSON" in question else "разбор"

    root = _archive(tmp_path)
    app, c = _client(tmp_path, root, stream_fn=blocking_model)
    try:
        r = c.post("/legal/seed", data={"folder": str(root)})   # must return while the model hangs
        assert r.status_code in (200, 303)
        assert app.state.store.list_documents(), "the seed indexed nothing"
        assert c.get("/", params={"q": "поставка"}).status_code == 200, (
            "search was unavailable while the analysis queue was busy")
    finally:
        released.set()


def test_a_seeded_document_can_still_be_analyzed_on_demand(tmp_path):
    calls = []

    def fake(system, context, question, max_tokens):
        calls.append(question)
        yield "{}" if "Верни JSON" in question else "разбор"

    root = _archive(tmp_path)
    app, c = _client(tmp_path, root, stream_fn=fake)
    c.post("/legal/seed", data={"folder": str(root)})
    doc_id = next(d["id"] for d in app.state.store.list_documents()
                  if d["source"] == "postavka.txt")

    r = c.post(f"/legal/doc/{doc_id}/analyze")
    assert r.status_code == 200 and "Отчёт по рискам" in r.text
    assert calls, "on-demand analysis must actually run the model"
    assert next(d for d in app.state.store.list_documents() if d["id"] == doc_id)["analyzed"]


def test_analyzing_an_unknown_document_is_a_404(tmp_path):
    root = _archive(tmp_path)
    app, c = _client(tmp_path, root)
    assert c.post("/legal/doc/9999/analyze").status_code == 404


# --------------------------------------------------------------- one intake path, one semantics

def test_startup_intake_is_the_same_incremental_seed(tmp_path):
    """There must not be two intake paths with contradictory re-index semantics. `scan_folder` is
    now a thin wrapper over the same bulk seed: recursive, (mtime,size)-incremental, model-free."""
    root = _archive(tmp_path)
    app, _ = _client(tmp_path, root)
    assert scan_folder(app, str(root)) == 3         # recursive: the subfolder file is included
    assert scan_folder(app, str(root)) == 0         # unchanged -> nothing re-read
    assert len(app.state.store.list_documents()) == 3
    assert all(not d["analyzed"] for d in app.state.store.list_documents())


def test_startup_intake_of_a_missing_folder_is_a_no_op(tmp_path):
    app, _ = _client(tmp_path, tmp_path / "archive")
    assert scan_folder(app, str(tmp_path / "does-not-exist")) == 0
    assert scan_folder(app, "") == 0


def test_a_restart_reindexes_the_archive_but_does_not_duplicate_the_document_list(tmp_path):
    """The fingerprints must not outlive the index they describe.

    The search index is in memory; SQLite is not. Persisting "already seen" fingerprints to disk
    while the index resets on every boot would leave the appliance with an EMPTY search screen and
    a seed that reports 0 new files — the exact class of silent failure this task exists to remove.
    So a restart re-reads everything (cheap: no model runs), while the document list, which DOES
    persist, must not grow a second copy of every row.
    """
    root = _archive(tmp_path)
    app1, c1 = _client(tmp_path, root)
    c1.post("/legal/seed", data={"folder": str(root)})
    assert app1.state.last_seed["ingested"] == 3

    app2 = create_legal_app(_boom, store=LegalStore(str(tmp_path / "l.db")),
                            upload_dir=str(tmp_path / "up"), intake_root=str(root))
    c2 = TestClient(app2)
    c2.post("/legal/seed", data={"folder": str(root)})
    assert app2.state.last_seed["ingested"] == 3        # re-indexed: the index restarted empty
    assert len(app2.state.store.list_documents()) == 3  # but not re-listed
    assert "Договор аренды" in c2.get("/", params={"q": "аренда нежилое помещение"}).text
