"""Seed the archive from a folder in one pass.

Exists because the archive is filled manually: without a bulk seed the search screen shows nothing
for the first weeks of the pilot, and the product fails on the scenario rather than on quality.

Reached from `webapp.create_legal_app`'s `POST /legal/seed` route and from `webapp.scan_folder`
(startup intake) — both go through the same call, so there is exactly ONE set of re-index
semantics in the product. Until 2026-08-01 this module was imported only by its own unit test:
every property documented below was true of the library and false of the shipped application.

Incremental by (mtime, size), so re-running over a growing share re-reads only what changed. One
unreadable file must not abort a seed of several hundred — failures are collected and reported.

Three defects were measured on 2026-08-01 and fixed here, cheap now and expensive after the pilot
starts:
  1. mtime ALONE is not a fingerprint. On a 1-second-granularity filesystem (SMB shares, some sync
     tools) a file edited within the same second it was ingested keeps its mtime — plan_ingest
     returned [] and the edit was silently lost until an unrelated later edit happened to bump the
     mtime. Fixed by comparing (mtime, size); a same-second edit almost always changes the size.
  2. seed_folder held every document's full text in memory before returning. Measured: 47 KB per
     document (50-document fixture, structure_aware chunking) -> ~225 MB for a 5000-document
     archive, staged before indexing even starts, on a box whose whole design point is to never
     swap. Fixed with an `on_document` sink: when given, documents are handed over one at a time
     and never accumulated.
  3. A document that extracts to zero pages (an image-only scan with no OCR layer) was counted as
     `ingested` — indistinguishable from a real success while contributing nothing searchable to
     the index. For an archive of scanned contracts that is the gap between "500 documents indexed"
     and a silently half-empty index. Fixed: such files land in their own `empty` bucket and are not
     counted as ingested.
"""
from pathlib import Path

from integrations.legal.doctypes import classify
from service.documents import extract, pages_to_docs

SUPPORTED = (".pdf", ".docx", ".txt", ".md")


def _fingerprint(path):
    """(mtime, size) — not mtime alone. On a 1-second-granularity filesystem (SMB shares, some sync
    tools) a file edited within the same second it was ingested keeps its mtime and would be
    skipped FOREVER, until an unrelated later edit happened to bump it. Measured 2026-08-01 by
    forcing mtime back with os.utime: plan_ingest returned [] and the edit was lost."""
    st = path.stat()
    return [st.st_mtime, st.st_size]


def plan_ingest(folder, known=None, rel_root=None):
    """Files under `folder` that need ingesting. `known` maps relative path -> [mtime, size]
    already seen (a list, so it round-trips through JSON when the caller persists it).

    `rel_root` names what those paths are relative to, defaulting to `folder`. Pass the ARCHIVE
    root when scanning one subfolder of it: otherwise the same file is "2024/договор.txt" after a
    full seed and "договор.txt" after a partial one, i.e. two identities for one document, and a
    partial re-seed silently duplicates everything it touches.
    """
    known = known or {}
    root = Path(folder)
    base = Path(rel_root) if rel_root else root
    out = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        rel = path.relative_to(base).as_posix()
        if known.get(rel) == _fingerprint(path):
            continue
        out.append(path)
    return out


def seed_folder(folder, known=None, on_progress=None, on_document=None, structure_aware=True,
                rel_root=None):
    """Ingest a folder. Returns {ingested, failed, empty, documents}.

    `on_document(doc)` — a sink called per document. When given, documents are handed over and NOT
    accumulated: measured 47 KB/document, so a 5000-document archive would otherwise hold ~225 MB
    before indexing starts, on a box whose design rule is never to swap. Omit it for small folders
    and tests, where the returned list is convenient.

    Each doc carries `rel` (its path relative to `rel_root`, POSIX) and `fingerprint`, so the caller
    can record exactly what it accepted and pass it back as `known` next time — recording a file
    the caller never actually indexed is how an incremental seed silently loses a document.

    `source` is the RELATIVE path, not the bare filename: two "договор.txt" in different year
    folders are different documents, and `ref_id` is built from `source`, so bare filenames would
    collide into one citation target. `pages_to_docs` still derives the human `title` with
    basename(), so a citation reads "договор.txt", not "2024/поставка/договор.txt".

    A file that extracts to no pages, or chunks to no docs (an image-only scan awaiting OCR), is
    reported in `empty` and NOT counted as ingested — it contributed nothing searchable.
    """
    base = Path(rel_root) if rel_root else Path(folder)
    planned = plan_ingest(folder, known=known, rel_root=rel_root)
    total = len(planned)
    documents, failed, empty = [], [], []
    ingested = 0
    for i, path in enumerate(planned, 1):
        rel = path.relative_to(base).as_posix()
        try:
            pages = extract(str(path))
            docs = pages_to_docs(pages, source=rel, structure_aware=structure_aware)
            if not pages or not docs:
                empty.append({"name": rel,
                              "reason": "нет извлекаемого текста (вероятно, скан без OCR)"})
            else:
                body = "\n".join(d.get("text", "") for d in docs)
                doc_type = classify(path.stem, body)
                for d in docs:
                    d["kind"] = doc_type
                doc = {"source": rel, "rel": rel, "path": str(path), "doc_type": doc_type,
                       "pages": len(pages), "docs": docs, "mtime": path.stat().st_mtime,
                       "fingerprint": _fingerprint(path)}
                ingested += 1
                if on_document is not None:
                    on_document(doc)
                else:
                    documents.append(doc)
        except Exception as ex:
            failed.append({"name": rel, "error": f"{type(ex).__name__}: {ex}"})
        if on_progress:
            on_progress(i, total, rel)
    return {"ingested": ingested, "failed": failed, "empty": empty, "documents": documents}
