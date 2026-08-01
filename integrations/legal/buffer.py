"""Collected formulations on their way into a draft.

Deliberately keeps the citation with every item: the assembled draft is a working document a
lawyer must be able to check line by line, so a wording that arrives without its source is worse
than one that never arrived.
"""
from integrations.legal.citation import format_citation


class FormulationBuffer:
    """In-memory and per-PROCESS, not per-session: `webapp.py` holds one instance on `app.state`,
    so the whole team collects into the same draft and each lawyer sees the others' clauses. That
    is the honest scope of a single-team appliance without a session store, and the buffer page
    says so to the user. Do not read "per-session" into this class — an earlier version of this
    docstring claimed it and contradicted both the code and the UI.

    Ordered by insertion; `doc_id` is the identity, so clicking the same result twice does not
    duplicate a clause in the draft."""

    def __init__(self):
        self._items = {}

    def add(self, hit):
        """Last write wins, insertion order preserved. Re-adding a part after the document was
        re-indexed must bring the corrected text: `setdefault` kept the stale copy, which left the
        draft asserting wording the cited source no longer contains."""
        doc_id = (hit or {}).get("doc_id")
        if not doc_id:
            raise ValueError("формулировка без doc_id: её нельзя ни процитировать, ни открыть")
        if not (hit.get("text") or "").strip():
            raise ValueError(f"формулировка {doc_id} без текста")
        self._items[doc_id] = dict(hit)

    def remove(self, doc_id):
        self._items.pop(doc_id, None)

    def clear(self):
        self._items.clear()

    def items(self):
        return list(self._items.values())

    def count(self):
        return len(self._items)

    def assemble(self):
        """Wordings joined for a draft, each followed by its citation."""
        blocks = []
        for it in self._items.values():
            cite = format_citation(it.get("title"), it.get("page"), it.get("clause_nums"))
            # it["text"] is safe here: add() guarantees it exists and is non-empty
            blocks.append(f"{it['text'].strip()}\n[{cite}]" if cite else it["text"].strip())
        return "\n\n".join(blocks)
