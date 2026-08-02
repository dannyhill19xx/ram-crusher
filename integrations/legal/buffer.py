"""Collected formulations on their way into a draft.

Deliberately keeps the citation with every item: the assembled draft is a working document a
lawyer must be able to check line by line, so a wording that arrives without its source is worse
than one that never arrived.
"""
import threading

from integrations.legal.citation import format_citation
from integrations.legal.docx_export import xml_safe


class FormulationBuffer:
    """In-memory and per-PROCESS, not per-session: `webapp.py` holds one instance on `app.state`,
    so the whole team collects into the same draft and each lawyer sees the others' clauses. That
    is the honest scope of a single-team appliance without a session store, and the buffer page
    says so to the user. Do not read "per-session" into this class — an earlier version of this
    docstring claimed it and contradicted both the code and the UI.

    Ordered by insertion; `doc_id` is the identity, so clicking the same result twice does not
    duplicate a clause in the draft.

    SHARED means CONCURRENT. Every buffer route in `webapp.py` is a sync `def`, so Starlette runs
    them in the threadpool — measured on 2026-08-01, five handlers were inside the export route at
    once and four mutations landed inside a single `assemble()`. `assemble()` iterates the dict in
    a Python loop, so racing it against `add`/`remove` raised
    `RuntimeError: dictionary changed size during iteration` within 0.4 s, every run. Every method
    below therefore holds `_lock`, and `snapshot()` exists so a caller that needs the count and the
    text to agree can get them from one locked read instead of two calls that can straddle an edit.
    """

    def __init__(self):
        self._items = {}
        # Reentrant so that a future method built out of the others (snapshot() already is) does
        # not deadlock on itself. Contention is nil: the critical sections are microseconds of
        # string joining over a buffer holding tens of clauses.
        self._lock = threading.RLock()

    def add(self, hit):
        """Last write wins, insertion order preserved. Re-adding a part after the document was
        re-indexed must bring the corrected text: `setdefault` kept the stale copy, which left the
        draft asserting wording the cited source no longer contains.

        The wording is made XML-safe HERE, at the door, rather than at each export. A NUL out of an
        ordinary UTF-16 .txt (Notepad's "Unicode") is not whitespace, so nothing upstream strips it,
        and it used to sit in this SHARED buffer poisoning every export with a 500 until an operator
        bisected the list by hand. Cleaning on entry means every consumer is safe by construction —
        the buffer page, `assemble()`, `build_draft_docx`, and the filename hash in `webapp.py`,
        which UTF-8-encodes the assembled text and raised UnicodeEncodeError on a lone surrogate
        even after the .docx itself was fixed. The replacement character is visible in the buffer
        page, which is also the only thing that tells a lawyer WHICH collected wording was altered;
        `text_replacements` carries the count for a UI that wants to say it in words.
        """
        doc_id = (hit or {}).get("doc_id")
        if not doc_id:
            raise ValueError("формулировка без doc_id: её нельзя ни процитировать, ни открыть")
        if not (hit.get("text") or "").strip():
            raise ValueError(f"формулировка {doc_id} без текста")
        item = dict(hit)
        item["text"], item["text_replacements"] = xml_safe(item["text"])
        with self._lock:
            self._items[doc_id] = item

    def remove(self, doc_id):
        with self._lock:
            self._items.pop(doc_id, None)

    def clear(self):
        with self._lock:
            self._items.clear()

    def items(self):
        with self._lock:
            return list(self._items.values())

    def count(self):
        with self._lock:
            return len(self._items)

    def assemble(self):
        """Wordings joined for a draft, each followed by its citation."""
        with self._lock:
            values = list(self._items.values())
        blocks = []
        for it in values:
            cite = format_citation(it.get("title"), it.get("page"), it.get("clause_nums"))
            # it["text"] is safe here: add() guarantees it exists, is non-empty and is XML-safe
            blocks.append(f"{it['text'].strip()}\n[{cite}]" if cite else it["text"].strip())
        return "\n\n".join(blocks)

    def snapshot(self):
        """`(count, assembled_text)` describing ONE state of the buffer.

        `buffer_export` in webapp.py currently calls `assemble()` twice — once for the file, once
        for the filename hash — so on a shared buffer the download can be named after a state it
        does not contain. Fixing that route is not this module's business, but the atomic read it
        needs has to exist for the fix to be a one-liner.
        """
        with self._lock:
            return len(self._items), self.assemble()
