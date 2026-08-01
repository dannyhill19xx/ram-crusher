"""Document ingestion for the legal product (P0).

Extract text from PDF / DOCX / TXT into PER-PAGE units with the page number preserved, then map to
the neutral doc shape build_index consumes — carrying page-level provenance so every answer can cite
"стр. N". Heavy parsers (pypdf, python-docx) are imported LAZILY inside each extractor, so this
module and its tests work without those deps installed; a caller only hits an ImportError if it
actually asks to parse that format.

Page semantics (honest):
- PDF: real page numbers (1-based) from the file.
- DOCX / TXT: no physical pages exist until layout, so we emit BEST-EFFORT pseudo-pages by a
  character budget (~PSEUDO_PAGE_CHARS). Citations then read "≈ стр. N".
"""
import os
from typing import Callable, List, Optional

from service.structure import structure_split_pairs

Page = dict   # {"page": int, "text": str, "approx": bool}
Doc = dict    # {kind, ref_id, domain_id, title, text, source, page, approx, quote?}

PSEUDO_PAGE_CHARS = 3000


def _pseudo_pages(text: str, size: int = PSEUDO_PAGE_CHARS) -> List[Page]:
    text = text or ""
    if not text.strip():
        return []
    return [{"page": i + 1, "text": text[o:o + size], "approx": True}
            for i, o in enumerate(range(0, len(text), size))]


def extract_txt(path: str) -> List[Page]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return _pseudo_pages(fh.read())


def extract_pdf(path: str) -> List[Page]:
    try:
        from pypdf import PdfReader                     # lazy: only needed to parse a PDF
    except ImportError as ex:                           # pragma: no cover - env dependent
        raise ImportError("pypdf required for PDF ingestion: pip install pypdf") from ex
    reader = PdfReader(path)
    pages = []
    for i, pg in enumerate(reader.pages):
        txt = (pg.extract_text() or "").strip()
        if txt:
            pages.append({"page": i + 1, "text": txt, "approx": False})
    return pages


def extract_docx(path: str) -> List[Page]:
    try:
        import docx                                     # python-docx; lazy
    except ImportError as ex:                           # pragma: no cover - env dependent
        raise ImportError("python-docx required for DOCX ingestion: pip install python-docx") from ex
    doc = docx.Document(path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text and p.text.strip())
    return _pseudo_pages(text)                          # docx has no physical pages -> pseudo


_EXTRACTORS = {".pdf": extract_pdf, ".docx": extract_docx,
               ".txt": extract_txt, ".md": extract_txt, ".markdown": extract_txt}


def extract(path: str) -> List[Page]:
    """Dispatch by extension -> [{page, text, approx}]. Unknown extension -> ValueError."""
    ext = os.path.splitext(path)[1].lower()
    fn = _EXTRACTORS.get(ext)
    if fn is None:
        raise ValueError(f"unsupported document type: {ext or '(none)'}")
    return fn(path)


def _chunk(text: str, size: int, overlap: int) -> List[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    out, step = [], max(1, size - overlap)
    for o in range(0, len(text), step):
        piece = text[o:o + size].strip()
        if piece:
            out.append(piece)
        if o + size >= len(text):
            break
    return out


def pages_to_docs(pages: List[Page], source: str, domain: str = "", kind: str = "doc",
                  chunk_chars: int = 1500, overlap: int = 200,
                  structure_aware: bool = False) -> List[Doc]:
    """Map extracted pages to neutral docs, splitting long pages into chunks while KEEPING the page
    number. ref_id encodes page (+ chunk index) so a citation resolves to a page: 'source#p3' /
    'source#p3.2'. `page`/`source`/`approx` ride along for citation formatting (see rag links).

    `structure_aware=True` cuts a numbered document on its own clause boundaries and prefixes each
    part with a deterministic identity anchor instead of using the blind character window. Measured
    on multi-clause RU contracts: the answering clause reaches the prompt 0.406 -> 0.812 of the time
    at slightly fewer context tokens (service/structure.py has the table). Falls back to the
    character window for any page that is short or not numbered, so unstructured documents are
    unaffected.

    A structure-aware doc also carries `quote`: the same part WITHOUT the anchor. `text` is the
    string to index and score; `quote` is the string to show and export, because the anchor's
    identifying sentence is itself one of the document's clauses and quoting it under another
    clause's citation misattributes wording that a lawyer will paste into a real contract. Docs
    produced by the character-window fallback have no anchor and therefore no `quote` key at all —
    their `text` already is the source's words, and their dict shape is unchanged.
    """
    docs: List[Doc] = []
    title = os.path.basename(source) or source
    for pg in pages:
        pairs = None
        if structure_aware:
            pairs = structure_split_pairs(pg.get("text", ""), title=title)
        if pairs is None:
            pairs = [(piece, None) for piece in _chunk(pg.get("text", ""), chunk_chars, overlap)]
        for ci, (piece, quote) in enumerate(pairs):
            ref = f"{source}#p{pg['page']}" + (f".{ci + 1}" if len(pairs) > 1 else "")
            doc: Doc = {"kind": kind, "ref_id": ref, "domain_id": str(domain),
                        "title": title, "text": piece, "source": source,
                        "page": pg["page"], "approx": bool(pg.get("approx", False))}
            if quote is not None:
                doc["quote"] = quote
            docs.append(doc)
    return docs


def ingest_document(path: str, domain: str = "", kind: str = "doc",
                    chunk_chars: int = 1500, overlap: int = 200,
                    structure_aware: bool = False) -> List[Doc]:
    """End-to-end: a file path -> page-cited docs ready for build_index.

    `structure_aware=True` is the measured win for numbered documents (contracts); see
    pages_to_docs and service/structure.py."""
    return pages_to_docs(extract(path), source=os.path.basename(path), domain=domain, kind=kind,
                         chunk_chars=chunk_chars, overlap=overlap,
                         structure_aware=structure_aware)
