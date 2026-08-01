"""Bulk seeding of an existing archive. The spec's first risk: manual-only upload leaves the
search screen empty during the pilot."""
import os

from integrations.legal.bulk import plan_ingest, seed_folder


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def test_plans_every_supported_file(tmp_path):
    _write(tmp_path, "a.txt", "ДОГОВОР ПОСТАВКИ № 1")
    _write(tmp_path, "sub/b.txt", "ПРЕТЕНЗИЯ")
    _write(tmp_path, "notes.xlsx", "не поддерживается")
    planned = plan_ingest(tmp_path, known={})
    assert {p.name for p in planned} == {"a.txt", "b.txt"}


def test_skips_files_already_ingested_and_unchanged(tmp_path):
    f = _write(tmp_path, "a.txt", "ДОГОВОР ПОСТАВКИ № 1")
    known = {"a.txt": [f.stat().st_mtime, f.stat().st_size]}
    assert plan_ingest(tmp_path, known=known) == []


def test_reingests_a_changed_file(tmp_path):
    f = _write(tmp_path, "a.txt", "ДОГОВОР ПОСТАВКИ № 1")
    known = {"a.txt": [f.stat().st_mtime - 100, f.stat().st_size]}
    assert [p.name for p in plan_ingest(tmp_path, known=known)] == ["a.txt"]


def test_a_same_second_edit_with_a_different_size_is_still_reingested(tmp_path):
    """mtime alone would floor to the same value on a 1-second-granularity filesystem; size catches
    the edit that mtime misses. Reproduces the hazard measured 2026-08-01: forcing the mtime back
    with os.utime (simulating a coarse filesystem) made mtime-only plan_ingest return [] and lose
    the edit."""
    f = _write(tmp_path, "a.txt", "ДОГОВОР ПОСТАВКИ № 1")
    known = {"a.txt": [f.stat().st_mtime, f.stat().st_size]}
    recorded_mtime = known["a.txt"][0]
    _write(tmp_path, "a.txt", "ДОГОВОР ПОСТАВКИ № 1 -- ИЗМЕНЕНО, ТЕКСТ СТАЛ ДЛИННЕЕ")
    os.utime(f, (recorded_mtime, recorded_mtime))  # simulate a same-second edit on a coarse FS
    assert [p.name for p in plan_ingest(tmp_path, known=known)] == ["a.txt"]


def test_seed_reports_progress_and_classifies(tmp_path):
    _write(tmp_path, "a.txt", "ДОГОВОР ПОСТАВКИ № 1\n1. Поставщик передаёт товар.")
    _write(tmp_path, "b.txt", "ПРЕТЕНЗИЯ\n1. Требуем уплаты неустойки.")
    seen = []
    result = seed_folder(tmp_path, on_progress=lambda done, total, name: seen.append((done, total)))
    assert result["ingested"] == 2
    assert result["failed"] == []
    assert sorted(d["doc_type"] for d in result["documents"]) == ["claim", "supply"]
    assert seen[-1] == (2, 2)


def test_one_bad_file_does_not_stop_the_seed(tmp_path):
    _write(tmp_path, "good.txt", "ДОГОВОР ПОСТАВКИ № 1")
    (tmp_path / "bad.pdf").write_bytes(b"not really a pdf")
    result = seed_folder(tmp_path)
    assert result["ingested"] == 1
    assert [f["name"] for f in result["failed"]] == ["bad.pdf"]


def test_empty_folder_is_not_an_error(tmp_path):
    result = seed_folder(tmp_path)
    assert result["ingested"] == 0 and result["documents"] == []


def test_the_sink_path_does_not_accumulate_documents(tmp_path):
    """A 5000-document archive at the measured 47 KB/document would stage ~225 MB before indexing."""
    _write(tmp_path, "a.txt", "ДОГОВОР ПОСТАВКИ № 1\n1. Поставщик передаёт товар.")
    _write(tmp_path, "b.txt", "ПРЕТЕНЗИЯ\n1. Требуем уплаты неустойки.")
    seen = []
    result = seed_folder(tmp_path, on_document=seen.append)
    assert result["ingested"] == 2
    assert result["documents"] == []
    assert sorted(d["doc_type"] for d in seen) == ["claim", "supply"]


def test_a_document_with_no_extractable_text_is_reported_not_counted_as_ingested(tmp_path):
    """An image-only scan extracts to nothing. Counting it as ingested tells a lawyer the archive
    is searchable when part of it is invisible — the failure mode that makes a pilot look fine and
    return nothing."""
    _write(tmp_path, "scan.txt", "   \n  \n ")
    _write(tmp_path, "good.txt", "ДОГОВОР ПОСТАВКИ № 1\n1. Поставщик передаёт товар.")
    result = seed_folder(tmp_path)
    assert result["ingested"] == 1
    assert [e["name"] for e in result["empty"]] == ["scan.txt"]
    assert result["failed"] == []
