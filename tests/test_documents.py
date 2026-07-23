import pytest

from service.documents import (_chunk, _pseudo_pages, extract, ingest_document,
                               pages_to_docs)


def test_pseudo_pages_split_by_char_budget():
    pages = _pseudo_pages("x" * 7000, size=3000)
    assert [p["page"] for p in pages] == [1, 2, 3]
    assert all(p["approx"] for p in pages)
    assert "".join(p["text"] for p in pages) == "x" * 7000


def test_chunk_overlaps_and_covers():
    text = "".join(chr(65 + (i % 26)) for i in range(200))   # A..Z repeating (period 26)
    chunks = _chunk(text, size=80, overlap=20)               # window 80, step 60
    assert len(chunks) >= 3
    assert chunks[0][:5] != chunks[1][:5]                    # window advanced by step, not stuck
    assert text.startswith(chunks[0]) and chunks[-1] in text  # covers start..end


def test_pages_to_docs_preserve_page_and_ref():
    pages = [{"page": 1, "text": "short one", "approx": False},
             {"page": 3, "text": "y" * 3200, "approx": False}]   # page 3 splits into 2+ chunks
    docs = pages_to_docs(pages, source="case.pdf", domain="C-1", chunk_chars=1500, overlap=200)
    d1 = [d for d in docs if d["page"] == 1]
    d3 = [d for d in docs if d["page"] == 3]
    assert len(d1) == 1 and d1[0]["ref_id"] == "case.pdf#p1"        # single chunk -> no suffix
    assert len(d3) >= 2 and d3[0]["ref_id"] == "case.pdf#p3.1"      # multi-chunk -> .N suffix
    assert all(d["source"] == "case.pdf" and d["title"] == "case.pdf" for d in docs)
    assert all(d["domain_id"] == "C-1" and d["kind"] == "doc" for d in docs)


def test_extract_dispatch_txt(tmp_path):
    p = tmp_path / "note.txt"
    p.write_text("Договор между сторонами.\n" * 200, encoding="utf-8")
    pages = extract(str(p))
    assert pages and pages[0]["approx"] is True                    # txt -> pseudo pages
    assert "Договор" in pages[0]["text"]


def test_extract_unknown_extension_raises(tmp_path):
    p = tmp_path / "x.zip"; p.write_text("z", encoding="utf-8")
    with pytest.raises(ValueError):
        extract(str(p))


def test_ingest_document_end_to_end(tmp_path):
    p = tmp_path / "reshenie.txt"
    p.write_text("Суд установил. " * 500, encoding="utf-8")        # ~7000 chars -> pseudo pages
    docs = ingest_document(str(p), domain="D-9")
    assert docs and all(d["source"] == "reshenie.txt" for d in docs)
    assert {d["page"] for d in docs} == set(range(1, docs[-1]["page"] + 1))   # contiguous pages
    assert all(d["ref_id"].startswith("reshenie.txt#p") for d in docs)
