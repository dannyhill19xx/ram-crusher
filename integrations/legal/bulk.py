"""Seed the archive from a folder in one pass.

Exists because the archive is filled manually: without a bulk seed the search screen shows nothing
for the first weeks of the pilot, and the product fails on the scenario rather than on quality.

Incremental by mtime, so re-running over a growing share re-reads only what changed. One unreadable
file must not abort a seed of several hundred — failures are collected and reported.
"""
from pathlib import Path

from integrations.legal.doctypes import classify
from service.documents import extract, pages_to_docs

SUPPORTED = (".pdf", ".docx", ".txt", ".md")


def plan_ingest(folder, known=None):
    """Files under `folder` that need ingesting. `known` maps relative path -> mtime already seen."""
    known = known or {}
    root = Path(folder)
    out = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        rel = path.relative_to(root).as_posix()
        if rel in known and known[rel] >= path.stat().st_mtime:
            continue
        out.append(path)
    return out


def seed_folder(folder, known=None, on_progress=None, structure_aware=True):
    """Ingest a folder. Returns {ingested, failed, documents} where each document carries its
    docs (for the index), source name, doc_type and mtime."""
    planned = plan_ingest(folder, known=known)
    total = len(planned)
    documents, failed = [], []
    for i, path in enumerate(planned, 1):
        try:
            pages = extract(str(path))
            docs = pages_to_docs(pages, source=path.name, structure_aware=structure_aware)
            body = "\n".join(d.get("text", "") for d in docs)
            doc_type = classify(path.stem, body)
            for d in docs:
                d["kind"] = doc_type
            documents.append({"source": path.name, "path": str(path), "doc_type": doc_type,
                              "pages": len(pages), "docs": docs,
                              "mtime": path.stat().st_mtime})
        except Exception as ex:
            failed.append({"name": path.name, "error": f"{type(ex).__name__}: {ex}"})
        if on_progress:
            on_progress(i, total, path.name)
    return {"ingested": len(documents), "failed": failed, "documents": documents}
