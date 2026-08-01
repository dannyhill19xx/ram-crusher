# Legal Precedent Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the legal appliance into a precedent-search application: a lawyer searches the whole archive in Russian, gets back the exact contract *part* that answers them with a page-and-clause-range citation, and reuses that wording in a draft.

**Architecture:** The retrieval core already returns parts (`service/structure.py`, measured 0.406 → 0.812 grounding). This plan exposes those parts through a new `search_clauses()` seam in the engine, adds bulk archive seeding and document-type classification, and rebuilds the legal UI around search — with all assets vendored so the appliance still works offline. Tenant-specific pieces (document types, formulation buffer) live in `integrations/legal/`; the engine stays domain-agnostic, enforced by `tests/test_layering.py`.

**Tech Stack:** Python 3.11, FastAPI, pytest, existing `service/` engine (BM25 + fastembed hybrid, llama.cpp generation), SQLite via `integrations/legal/store.py`.

**Spec:** `docs/superpowers/specs/2026-08-01-legal-precedent-search-design.md`

---

## File Structure

| File | Responsibility | New? |
|---|---|---|
| `service/structure.py` | add `clause_numbers_in()` — which numbered clauses a part contains | modify |
| `service/rag.py` | add `search_clauses()` — return parts with coordinates, not packed prompt text | modify |
| `integrations/legal/doctypes.py` | classify a document into the holding's types; deterministic rules | **create** |
| `integrations/legal/bulk.py` | walk a folder, ingest new/changed files, report progress | **create** |
| `integrations/legal/buffer.py` | collect chosen formulations for a draft | **create** |
| `integrations/legal/assets/` | vendored Tailwind CSS + fonts so the UI needs no network | **create** |
| `integrations/legal/webapp.py` | search-first UI wired to the above | modify |
| `tests/test_clause_search.py` | `clause_numbers_in` + `search_clauses` | **create** |
| `tests/test_doctypes.py` | classification | **create** |
| `tests/test_bulk_ingest.py` | folder seeding, incremental re-index | **create** |
| `tests/test_buffer.py` | formulation buffer | **create** |
| `tests/test_offline_assets.py` | no external URLs in served HTML | **create** |

Tasks 1–2 alone produce working software: clause-level search with range citations, callable from the existing UI.

---

### Task 1: Clause numbers inside a part

A part groups several adjacent clauses (verified: part 1 = clauses 1–4). The citation must show that range, so we need to know which numbers a part contains.

**Files:**
- Modify: `service/structure.py`
- Test: `tests/test_clause_search.py`

- [ ] **Step 1: Write the failing test**

```python
"""Tests for clause-level search: which clauses a part contains, and the search seam."""
from service.structure import clause_numbers_in


def test_finds_the_clause_numbers_a_part_contains():
    part = ("1. Предметом договора является поставка товара. "
            "2. Стоимость составляет 250000 рублей. "
            "3. Срок поставки — 30 дней.")
    assert clause_numbers_in(part) == ["1", "2", "3"]


def test_ignores_decimals_inside_amounts():
    """"0.15 процента" must not read as clause 0 or 15 — the same trap the splitter avoids."""
    assert clause_numbers_in("4. Неустойка составляет 0.15 процента за день.") == ["4"]


def test_supports_sub_numbered_clauses():
    assert clause_numbers_in("4.1. Оплата в течение 5 дней. 4.2. Приёмка актом.") == ["4.1", "4.2"]


def test_unnumbered_text_has_no_clauses():
    assert clause_numbers_in("Обычный абзац без нумерации.") == []


def test_empty_input_is_empty_list():
    assert clause_numbers_in("") == []
    assert clause_numbers_in(None) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_clause_search.py -q`
Expected: FAIL — `ImportError: cannot import name 'clause_numbers_in'`

- [ ] **Step 3: Write minimal implementation**

Add to `service/structure.py`, directly after `find_clauses`:

```python
def clause_numbers_in(text):
    """The numbered clauses present in `text`, in order of appearance, as strings ("4", "4.1").

    Kept separate from find_clauses because the CITATION needs the numbers while the SPLITTER
    needs the text. Uses the same narrow pattern as _CLAUSE_START, so "0.15 процента" cannot be
    read as a clause opener — a looser regex would cite a penalty rate as a clause number.
    """
    if not text:
        return []
    return [m.group(1) for m in re.finditer(r"(?:^|\s)(\d{1,3}(?:\.\d{1,2})?)\.\s", text)]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_clause_search.py -q`
Expected: PASS, 5 passed

- [ ] **Step 5: Commit**

```bash
git add service/structure.py tests/test_clause_search.py
git commit -m "feat(structure): expose the clause numbers a part contains, for range citations"
```

---

### Task 2: `search_clauses()` — the engine seam

Today `retrieve_and_pack` returns prompt text plus links. The UI needs the parts themselves with coordinates.

**Files:**
- Modify: `service/rag.py`
- Test: `tests/test_clause_search.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_clause_search.py`:

```python
from ramcrusher.store import ContextStore
from service.rag import search_clauses


def _store(docs):
    st = ContextStore(chunk_tokens=1000, overlap=0)
    st.ingest_docs(docs)
    return st


DOCS = [
    {"text": "1. Предметом договора является залог товаров в обороте. "
             "2. Стоимость предмета залога 45000000 рублей.",
     "kind": "contract", "ref_id": "z1.pdf#p2", "title": "Договор залога № 88", "page": 2},
    {"text": "1. Поставщик передаёт товар. 2. Неустойка 0.15 процента за день просрочки.",
     "kind": "contract", "ref_id": "p1.pdf#p5", "title": "Договор поставки № 12", "page": 5},
]


def test_returns_parts_with_coordinates_not_prompt_text():
    hits = search_clauses(_store(DOCS), "залог товаров в обороте", k=5)
    assert hits, "expected at least one hit"
    top = hits[0]
    assert top["doc_id"] == "z1.pdf#p2"
    assert top["title"] == "Договор залога № 88"
    assert top["page"] == 2
    assert top["clause_nums"] == ["1", "2"]
    assert "залог товаров в обороте" in top["text"]
    assert top["score"] > 0


def test_orders_by_relevance():
    hits = search_clauses(_store(DOCS), "неустойка просрочка", k=5)
    assert hits[0]["doc_id"] == "p1.pdf#p5"


def test_respects_k():
    assert len(search_clauses(_store(DOCS), "договор", k=1)) <= 1


def test_zero_score_hits_are_dropped_so_the_ui_can_show_nothing():
    """An empty result list is the honest answer to a query the archive cannot serve."""
    assert search_clauses(_store(DOCS), "квантовая хромодинамика", k=5) == []


def test_kind_filter_narrows_results():
    docs = DOCS + [{"text": "1. Настоящая претензия направлена в связи с просрочкой.",
                    "kind": "claim", "ref_id": "c1.pdf#p1", "title": "Претензия", "page": 1}]
    hits = search_clauses(_store(docs), "просрочка", k=5, kinds=["claim"])
    assert hits and all(h["kind"] == "claim" for h in hits)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_clause_search.py -q`
Expected: FAIL — `ImportError: cannot import name 'search_clauses'`

- [ ] **Step 3: Write minimal implementation**

Add to `service/rag.py`, after `retrieve_and_pack`:

```python
def search_clauses(store: ContextStore, query, k=10, kinds=(), domain=()):
    """Return the matching PARTS with their coordinates, ranked — the search seam.

    Distinct from retrieve_and_pack, which packs prompt text for generation under a budget. Here
    the caller is a human reading results, so nothing is packed or truncated: each hit carries
    where it came from (`doc_id`, `page`, `clause_nums`) so the UI can cite it and open the
    document at that place.

    Hits with score <= 0 are dropped rather than ranked. An empty list is the honest answer to a
    query the archive cannot serve; padding it with the least-irrelevant part is how a retriever
    invites confabulation (see the abstain work of 2026-07-30).
    """
    kind_set, domain_set = set(kinds or ()), set(domain or ())
    out = []
    for chunk, score in store.retrieve_scored(query, k=max(k * 3, k)):
        if score <= 0:
            continue
        if kind_set and chunk.kind not in kind_set:
            continue
        if domain_set and chunk.domain_id not in domain_set:
            continue
        out.append({
            "doc_id": chunk.ref_id,
            "title": chunk.title or chunk.source,
            "kind": chunk.kind,
            "page": chunk.page,
            "clause_nums": clause_numbers_in(chunk.text),
            "text": chunk.text,
            "score": float(score),
        })
        if len(out) >= k:
            break
    return out
```

Add the import at the top of `service/rag.py`:

```python
from service.structure import clause_numbers_in
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_clause_search.py -q`
Expected: PASS, 10 passed

- [ ] **Step 5: Verify the layering gate still holds**

Run: `python -m pytest tests/test_layering.py -q`
Expected: PASS — `service/rag.py` must not have acquired tenant knowledge

- [ ] **Step 6: Commit**

```bash
git add service/rag.py tests/test_clause_search.py
git commit -m "feat(rag): search_clauses returns parts with coordinates for the search UI"
```

---

### Task 3: Citation formatting — the range, not a single number

**Files:**
- Create: `integrations/legal/citation.py`
- Test: `tests/test_citation.py`

- [ ] **Step 1: Write the failing test**

```python
"""Citation rendering. The spec forbids citing a single clause number when a part spans several:
that would state a precision we do not have."""
from integrations.legal.citation import format_citation


def test_single_clause_part_cites_one_number():
    assert format_citation("Договор поставки № 12", 3, ["4"]) == "Договор поставки № 12 · стр. 3 · п. 4"


def test_multi_clause_part_cites_a_range():
    assert format_citation("Договор залога № 88", 2, ["5", "6", "7", "8", "9"]) == \
        "Договор залога № 88 · стр. 2 · п. 5–9"


def test_two_clauses_still_render_as_a_range():
    assert format_citation("Доп. соглашение", 1, ["1", "2"]) == "Доп. соглашение · стр. 1 · п. 1–2"


def test_unnumbered_part_cites_the_page_only():
    assert format_citation("Локальный документ", 7, []) == "Локальный документ · стр. 7"


def test_missing_page_is_omitted_not_faked():
    assert format_citation("Претензия", None, ["2"]) == "Претензия · п. 2"


def test_uses_an_en_dash_not_a_hyphen():
    """Typographic detail the design system cares about; also makes ranges scannable."""
    assert "–" in format_citation("Д", 1, ["1", "5"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_citation.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'integrations.legal.citation'`

- [ ] **Step 3: Write minimal implementation**

```python
"""Rendering a citation a lawyer can verify.

A part usually spans several clauses (service/structure.py groups them to reach its size target),
so the citation shows the RANGE it covers. Naming one clause would misstate a precision the
retrieval unit does not have; the specific matching clause is highlighted when the document opens.
"""


def format_citation(title, page, clause_nums):
    """'Договор залога № 88 · стр. 2 · п. 5–9'. Absent parts are omitted, never invented."""
    bits = [str(title).strip()] if title else []
    if page is not None:
        bits.append(f"стр. {page}")
    nums = [n for n in (clause_nums or []) if n]
    if len(nums) == 1:
        bits.append(f"п. {nums[0]}")
    elif len(nums) > 1:
        bits.append(f"п. {nums[0]}–{nums[-1]}")
    return " · ".join(bits)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_citation.py -q`
Expected: PASS, 6 passed

- [ ] **Step 5: Commit**

```bash
git add integrations/legal/citation.py tests/test_citation.py
git commit -m "feat(legal): cite a clause RANGE, not a single number we cannot justify"
```

---

### Task 4: Document-type classification

**Files:**
- Create: `integrations/legal/doctypes.py`
- Test: `tests/test_doctypes.py`

- [ ] **Step 1: Write the failing test**

```python
"""Document types of the holding's legal work. Deterministic rules, no model call: classification
runs on every ingested file and a model pass per document is unaffordable during a bulk seed."""
from integrations.legal.doctypes import DOC_TYPES, classify


def test_recognises_a_supply_contract():
    assert classify("ДОГОВОР ПОСТАВКИ № 44/2026", "") == "supply"


def test_recognises_a_pledge_contract():
    assert classify("ДОГОВОР ЗАЛОГА товаров в обороте", "") == "pledge"


def test_recognises_a_protocol_of_disagreement():
    assert classify("ПРОТОКОЛ РАЗНОГЛАСИЙ к договору поставки", "") == "disagreement"


def test_recognises_a_supplementary_agreement():
    assert classify("ДОПОЛНИТЕЛЬНОЕ СОГЛАШЕНИЕ № 1", "") == "addendum"


def test_recognises_a_claim():
    assert classify("ПРЕТЕНЗИЯ об уплате неустойки", "") == "claim"


def test_recognises_a_credit_agreement():
    assert classify("КРЕДИТНОЕ СОГЛАШЕНИЕ № 19-К", "") == "credit"


def test_recognises_leasing_and_insurance():
    assert classify("ДОГОВОР ЛИЗИНГА оборудования", "") == "leasing"
    assert classify("ДОГОВОР СТРАХОВАНИЯ имущества", "") == "insurance"


def test_falls_back_to_the_body_when_the_title_is_a_filename():
    assert classify("scan_001.pdf", "ПРОТОКОЛ РАЗНОГЛАСИЙ к договору аренды") == "disagreement"


def test_unknown_document_is_labelled_other_not_guessed():
    """A wrong type is worse than no type: it silently filters the document out of searches."""
    assert classify("Записка", "Произвольный текст без признаков вида документа") == "other"


def test_every_type_has_a_russian_label_for_the_ui():
    for key in DOC_TYPES:
        assert DOC_TYPES[key] and isinstance(DOC_TYPES[key], str)


def test_more_specific_type_wins_over_the_generic_one():
    """"Договор залога" contains "договор" — the generic supply rule must not shadow it."""
    assert classify("ДОГОВОР ЗАЛОГА № 5", "") == "pledge"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_doctypes.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'integrations.legal.doctypes'`

- [ ] **Step 3: Write minimal implementation**

```python
"""Document types of the holding's legal work, and a deterministic classifier.

No model call on purpose: classification runs on every file during a bulk archive seed, where a
per-document model pass would take hours on CPU. Rules are ordered most-specific-first, because
"договор залога" contains "договор" and the generic rule would otherwise shadow it.

A document the rules do not recognise is labelled `other`, never guessed. A wrong type is worse
than no type: the type is a search filter, so a misfiled document silently disappears from the
lawyer's results.
"""
import re

DOC_TYPES = {
    "supply": "Договор поставки",
    "lease": "Договор аренды",
    "pledge": "Договор залога",
    "surety": "Договор поручительства",
    "credit": "Кредитное соглашение",
    "leasing": "Договор лизинга",
    "insurance": "Договор страхования",
    "addendum": "Доп. соглашение",
    "disagreement": "Протокол разногласий",
    "claim": "Претензия",
    "lawsuit": "Исковое заявление",
    "local": "Локальный документ",
    "other": "Прочее",
}

# Ordered: the first match wins, so specific contract kinds precede the generic ones.
_RULES = [
    ("disagreement", r"протокол\s+разногласий"),
    ("addendum", r"дополнительное\s+соглашение|доп\.\s*соглашение"),
    ("claim", r"\bпретензия\b"),
    ("lawsuit", r"исковое\s+заявление|\bиск\b"),
    ("pledge", r"договор\s+залога|\bзалог[а-я]*\s+товаров"),
    ("surety", r"договор\s+поручительства|\bпоручительств"),
    ("credit", r"кредитн\w+\s+соглашение|кредитн\w+\s+договор"),
    ("leasing", r"договор\s+лизинга|\bлизинг"),
    ("insurance", r"договор\s+страхования|\bстрахован"),
    ("supply", r"договор\s+поставки"),
    ("lease", r"договор\s+аренды"),
    ("local", r"положение\s+о\b|регламент\b|инструкция\b|приказ\b"),
]


def classify(title, text=""):
    """Return a DOC_TYPES key. `title` is checked first (it is usually the document heading);
    the body is the fallback for scans whose title is just a filename."""
    for haystack in ((title or ""), (text or "")[:2000]):
        low = haystack.lower()
        for key, pattern in _RULES:
            if re.search(pattern, low):
                return key
    return "other"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_doctypes.py -q`
Expected: PASS, 11 passed

- [ ] **Step 5: Commit**

```bash
git add integrations/legal/doctypes.py tests/test_doctypes.py
git commit -m "feat(legal): deterministic document-type classification for search filters"
```

---

### Task 5: Bulk archive seeding

Without this the search screen is empty for weeks and the pilot demonstrates nothing (spec §8, risk 1).

**Files:**
- Create: `integrations/legal/bulk.py`
- Test: `tests/test_bulk_ingest.py`

- [ ] **Step 1: Write the failing test**

```python
"""Bulk seeding of an existing archive. The spec's first risk: manual-only upload leaves the
search screen empty during the pilot."""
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
    known = {"a.txt": f.stat().st_mtime}
    assert plan_ingest(tmp_path, known=known) == []


def test_reingests_a_changed_file(tmp_path):
    f = _write(tmp_path, "a.txt", "ДОГОВОР ПОСТАВКИ № 1")
    known = {"a.txt": f.stat().st_mtime - 100}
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_bulk_ingest.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'integrations.legal.bulk'`

- [ ] **Step 3: Write minimal implementation**

```python
"""Seed the archive from a folder in one pass.

Exists because the archive is filled manually: without a bulk seed the search screen shows nothing
for the first weeks of the pilot, and the product fails on the scenario rather than on quality.

Incremental by mtime, so re-running over a growing share re-reads only what changed. One unreadable
file must not abort a seed of several hundred — failures are collected and reported.
"""
import os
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_bulk_ingest.py -q`
Expected: PASS, 6 passed

- [ ] **Step 5: Commit**

```bash
git add integrations/legal/bulk.py tests/test_bulk_ingest.py
git commit -m "feat(legal): bulk folder seeding with incremental re-index and per-file failure isolation"
```

---

### Task 6: Formulation buffer

**Files:**
- Create: `integrations/legal/buffer.py`
- Test: `tests/test_buffer.py`

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_buffer.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'integrations.legal.buffer'`

- [ ] **Step 3: Write minimal implementation**

```python
"""Collected formulations on their way into a draft.

Deliberately keeps the citation with every item: the assembled draft is a working document a
lawyer must be able to check line by line, so a wording that arrives without its source is worse
than one that never arrived.
"""
from integrations.legal.citation import format_citation


class FormulationBuffer:
    """In-memory, per-session. Ordered by insertion; `doc_id` is the identity, so clicking the
    same result twice does not duplicate a clause in the draft."""

    def __init__(self):
        self._items = {}

    def add(self, hit):
        self._items.setdefault(hit["doc_id"], dict(hit))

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
            blocks.append(f"{it['text'].strip()}\n[{cite}]" if cite else it["text"].strip())
        return "\n\n".join(blocks)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_buffer.py -q`
Expected: PASS, 6 passed

- [ ] **Step 5: Commit**

```bash
git add integrations/legal/buffer.py tests/test_buffer.py
git commit -m "feat(legal): formulation buffer that carries citations into the draft"
```

---

### Task 7: Offline assets — no external requests

The mockups pulled fonts, Tailwind and an avatar photo from Google. The appliance runs air-gapped, and a request leaving the customer's contour is incompatible with attorney-client privilege.

**Files:**
- Create: `integrations/legal/assets/app.css`
- Modify: `integrations/legal/webapp.py`
- Test: `tests/test_offline_assets.py`

- [ ] **Step 1: Write the failing test**

```python
"""The appliance must make zero outbound requests. Verified against the SERVED html, not the
mockups: docs/legal/mockups/*.html are Stitch output and deliberately keep their CDN links."""
import re

from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app

EXTERNAL = re.compile(r"""["'(]\s*(?:https?:)?//(?!127\.0\.0\.1|localhost)""", re.I)


def _client():
    return TestClient(create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"])))


def test_home_page_has_no_external_references():
    html = _client().get("/").text
    found = EXTERNAL.findall(html)
    assert not found, f"served HTML reaches outside the contour: {found[:5]}"


def test_css_is_served_locally():
    r = _client().get("/assets/app.css")
    assert r.status_code == 200
    assert "text/css" in r.headers["content-type"]


def test_stylesheet_itself_has_no_external_imports():
    css = _client().get("/assets/app.css").text
    assert "@import" not in css or "//" not in css
    assert "fonts.googleapis.com" not in css


def test_no_avatar_image_is_requested():
    """The generated stock portrait in the mockup was an outbound call on every page load."""
    assert "googleusercontent" not in _client().get("/").text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_offline_assets.py -q`
Expected: FAIL — `/assets/app.css` returns 404

- [ ] **Step 3: Create the stylesheet and serve it**

Create `integrations/legal/assets/app.css` with the design-system tokens (no `@import`, system font stack so no font file has to ship):

```css
/* Offline by construction: no @import, no webfont. The system stack renders Cyrillic well on
   every target OS, and shipping font binaries would add megabytes to an air-gapped delivery. */
:root {
  --navy: #14243f; --gold: #b0894f; --mist: #f5f7fa; --line: #e3e8ef;
  --slate: #5c6b7f; --risk-high: #b23b3b; --risk-mid: #c98a2e;
  --sans: -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --serif: Georgia, "Times New Roman", serif;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--mist); color: #1f2833; font: 14px/1.5 var(--sans); }
h1, h2, h3 { font-family: var(--serif); color: var(--navy); margin: 0 0 12px; }
.top { background: var(--navy); color: #fff; padding: 12px 20px; display: flex;
       justify-content: space-between; align-items: center; }
.layout { display: grid; grid-template-columns: 240px 1fr 280px; gap: 0; height: calc(100vh - 52px); }
.col { overflow-y: auto; padding: 16px; }
.filters { background: #fff; border-right: 1px solid var(--line); }
.results { background: #fff; }
.related { background: var(--mist); border-left: 1px solid var(--line); }
.searchbar { display: flex; gap: 8px; margin-bottom: 6px; }
.searchbar input { flex: 1; padding: 12px 14px; font-size: 16px; border: 2px solid var(--navy);
                   border-radius: 4px; }
.searchbar button { background: var(--navy); color: #fff; border: 0; border-radius: 4px;
                    padding: 12px 24px; font-size: 15px; cursor: pointer; }
.hit { border-left: 3px solid var(--gold); background: #fcfaf6; padding: 10px 14px;
       margin-bottom: 10px; border-radius: 0 6px 6px 0; }
.hit .cite { color: var(--gold); font-size: 12px; font-weight: 600; display: block;
             margin-bottom: 4px; }
.hit .body { font-size: 15px; }
.hit mark { background: rgba(176, 137, 79, .25); padding: 0 2px; }
.hit .acts { margin-top: 8px; display: flex; gap: 10px; }
.hit .acts button { font-size: 12px; background: #fff; border: 1px solid var(--line);
                    border-radius: 4px; padding: 4px 8px; cursor: pointer; }
.sep { display: flex; align-items: center; gap: 10px; color: var(--slate);
       font-size: 11px; text-transform: uppercase; letter-spacing: .1em; margin: 18px 0 10px; }
.sep:before, .sep:after { content: ""; flex: 1; height: 1px; background: var(--line); }
.muted { color: var(--slate); font-size: 12px; }
.empty { text-align: center; padding: 60px 20px; }
.empty .drop { border: 2px dashed var(--line); border-radius: 8px; padding: 40px;
               color: var(--slate); }
```

In `integrations/legal/webapp.py`, replace the inline `_CSS` constant with a link and serve the file. Add near the other imports:

```python
from pathlib import Path

from fastapi.responses import FileResponse

_ASSETS = Path(__file__).parent / "assets"
```

Replace the `_CSS` definition with:

```python
_CSS = '<link rel="stylesheet" href="/assets/app.css">'
```

And register the route inside `create_legal_app`, next to the other routes:

```python
    @app.get("/assets/{name}")
    def asset(name: str):
        # Served from disk rather than a CDN: the appliance runs air-gapped, and an outbound
        # request from the customer's contour is incompatible with attorney-client privilege.
        path = (_ASSETS / name).resolve()
        if _ASSETS.resolve() not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(path, media_type="text/css" if name.endswith(".css") else None)
```

Add `HTTPException` to the existing `from fastapi import ...` line.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_offline_assets.py -q`
Expected: PASS, 4 passed

- [ ] **Step 5: Run the whole suite — the CSS move touches every page**

Run: `python -m pytest -q`
Expected: PASS, no regressions

- [ ] **Step 6: Commit**

```bash
git add integrations/legal/assets/app.css integrations/legal/webapp.py tests/test_offline_assets.py
git commit -m "fix(legal): serve CSS locally; the appliance must make zero outbound requests"
```

---

### Task 8: Search-first UI

**Files:**
- Modify: `integrations/legal/webapp.py`
- Test: `tests/test_search_ui.py`

- [ ] **Step 1: Write the failing test**

```python
"""The search screen is the application's front door (spec §4.1)."""
from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.rag import build_index

DOCS = [{"text": "1. Предметом договора является залог товаров в обороте. "
                 "2. Стоимость предмета залога 45000000 рублей.",
         "kind": "pledge", "ref_id": "z1.pdf#p2", "title": "Договор залога № 88", "page": 2}]


def _client(docs=DOCS):
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(docs))
    return TestClient(app)


def test_root_is_the_search_screen():
    html = _client().get("/").text
    assert "Поиск по" in html
    assert 'name="q"' in html


def test_search_returns_the_part_with_a_range_citation():
    html = _client().get("/?q=залог товаров в обороте").text
    assert "Договор залога № 88 · стр. 2 · п. 1–2" in html
    assert "залог товаров в обороте" in html


def test_matched_words_are_highlighted():
    assert "<mark>" in _client().get("/?q=залог").text


def test_each_hit_offers_the_three_actions():
    html = _client().get("/?q=залог").text
    for label in ("Открыть", "Скопировать", "Вставить в проект"):
        assert label in html


def test_empty_archive_shows_the_seeding_call_to_action_not_a_blank_page():
    """The pilot starts with nothing indexed; an empty screen would read as a broken product."""
    html = _client(docs=[]).get("/").text
    assert "Перетащите папку" in html


def test_a_query_with_no_matches_says_so_plainly():
    html = _client().get("/?q=квантовая хромодинамика").text
    assert "Ничего не найдено" in html
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_search_ui.py -q`
Expected: FAIL — the root page is the upload form, `"Поиск по"` is absent

- [ ] **Step 3: Write minimal implementation**

In `integrations/legal/webapp.py`, add the imports:

```python
import re as _re

from integrations.legal.citation import format_citation
from integrations.legal.doctypes import DOC_TYPES
from service.rag import search_clauses
```

Add the renderer above `create_legal_app`:

```python
def _highlight(text, query):
    """Wrap query words in <mark>. Escapes first: document text is untrusted input."""
    out = html.escape(text)
    for word in {w for w in _re.findall(r"\w{3,}", query or "", _re.UNICODE)}:
        out = _re.sub(f"({_re.escape(html.escape(word))})", r"<mark>\1</mark>", out, flags=_re.I)
    return out


def _render_hit(hit, query):
    cite = html.escape(format_citation(hit["title"], hit["page"], hit["clause_nums"]))
    return (f'<div class="hit"><span class="cite">{cite}</span>'
            f'<div class="body">{_highlight(hit["text"], query)}</div>'
            f'<div class="acts"><button>Открыть</button><button>Скопировать</button>'
            f'<button>Вставить в проект</button></div></div>')
```

Replace the body of the root route with:

```python
    @app.get("/", response_class=HTMLResponse)
    def home(q: str = ""):
        store = app.state.index
        total = len(getattr(store, "chunks", []))
        hits = search_clauses(store, q, k=10) if q and total else []
        if not total:
            body = ('<div class="empty"><h2>Архив пуст</h2>'
                    '<div class="drop">Перетащите папку с архивом документов<br>'
                    '<span class="muted">поиск заработает после индексации</span></div></div>')
        elif q and not hits:
            body = '<div class="empty"><h2>Ничего не найдено</h2>' \
                   '<div class="muted">Уточните запрос или снимите фильтры.</div></div>'
        else:
            exact = "".join(_render_hit(h, q) for h in hits[:3])
            rest = "".join(_render_hit(h, q) for h in hits[3:])
            body = exact + ('<div class="sep">Ниже — менее точные совпадения</div>' + rest
                            if rest else "")
        filters = "".join(f'<label><input type="checkbox" name="kind" value="{k}"> {html.escape(v)}</label><br>'
                          for k, v in DOC_TYPES.items())
        return _page(f'''
          <div class="layout">
            <div class="col filters"><h3>Фильтры</h3>{filters}</div>
            <div class="col results">
              <form class="searchbar" method="get" action="/">
                <input type="text" name="q" value="{html.escape(q)}"
                       placeholder="Как мы формулировали залог товаров в обороте?">
                <button type="submit">Найти</button>
              </form>
              <div class="muted">Поиск по {total} фрагментам архива · со ссылкой на документ и страницу</div>
              <div style="margin-top:16px;">{body}</div>
              <div class="muted" style="margin-top:24px;">
                Результаты — кандидаты для проверки юристом. Формулировки приведены дословно из архива.</div>
            </div>
            <div class="col related"><h3>Похожие документы</h3><div class="muted">—</div></div>
          </div>''')
```

Store the index on app state so the route can read it — inside `create_legal_app`, after `idx` is built:

```python
    app.state.index = idx
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_search_ui.py -q`
Expected: PASS, 6 passed

- [ ] **Step 5: Run the whole suite and the retrieval gate**

Run: `python -m pytest -q && python -m bench run --suites retrieval --repeats 3`
Expected: all tests PASS; gate `VERDICT: UNCHANGED`, exit 0

- [ ] **Step 6: Commit**

```bash
git add integrations/legal/webapp.py tests/test_search_ui.py
git commit -m "feat(legal): search-first screen with range citations and highlighted matches"
```

---

### Task 9: Open a document at the found part (spec §4.2)

Task 8 renders an "Открыть" button that goes nowhere. A citation the lawyer cannot follow is
exactly the checkability the product sells.

**Files:**
- Modify: `integrations/legal/webapp.py`
- Test: `tests/test_document_view.py`

- [ ] **Step 1: Write the failing test**

```python
"""Following a citation. The result list shows a part; clicking it must land on that part inside
the whole document, with the surrounding clauses readable."""
from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.rag import build_index

DOCS = [
    {"text": "1. Предметом договора является залог товаров в обороте.",
     "kind": "pledge", "ref_id": "z1.pdf#p2.1", "title": "Договор залога № 88", "page": 2},
    {"text": "2. Стоимость предмета залога 45000000 рублей.",
     "kind": "pledge", "ref_id": "z1.pdf#p2.2", "title": "Договор залога № 88", "page": 2},
    {"text": "3. Залогодатель обязуется поддерживать неснижаемый остаток.",
     "kind": "pledge", "ref_id": "z1.pdf#p3.1", "title": "Договор залога № 88", "page": 3},
]


def _client():
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(DOCS))
    return TestClient(app)


def test_shows_every_part_of_the_requested_document():
    html = _client().get("/legal/doc?src=z1.pdf").text
    assert "залог товаров в обороте" in html
    assert "45000000" in html
    assert "неснижаемый остаток" in html


def test_marks_the_requested_part_as_current():
    html = _client().get("/legal/doc?src=z1.pdf&part=z1.pdf%23p2.2").text
    assert 'id="z1.pdf#p2.2"' in html
    assert "current" in html


def test_parts_are_ordered_by_page():
    html = _client().get("/legal/doc?src=z1.pdf").text
    assert html.index("залог товаров") < html.index("неснижаемый остаток")


def test_unknown_document_is_a_404_not_an_empty_page():
    assert _client().get("/legal/doc?src=nope.pdf").status_code == 404


def test_document_view_carries_page_citations():
    html = _client().get("/legal/doc?src=z1.pdf").text
    assert "стр. 2" in html and "стр. 3" in html
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_document_view.py -q`
Expected: FAIL — 404 on `/legal/doc` (route does not exist)

- [ ] **Step 3: Write minimal implementation**

Add to `integrations/legal/webapp.py` inside `create_legal_app`:

```python
    @app.get("/legal/doc", response_class=HTMLResponse)
    def document(src: str, part: str = ""):
        """The whole document, anchored at the part the citation pointed to.

        Parts are matched by the `source#page.index` prefix of ref_id, so a citation stays valid
        as the archive grows — nothing depends on a chunk's position in the index.
        """
        chunks = [c for c in getattr(app.state.index, "chunks", [])
                  if (c.ref_id or "").split("#")[0] == src]
        if not chunks:
            raise HTTPException(status_code=404, detail="документ не найден")
        chunks.sort(key=lambda c: (c.page or 0, c.ref_id or ""))
        blocks = []
        for c in chunks:
            cls = "hit current" if c.ref_id == part else "hit"
            cite = html.escape(format_citation(c.title, c.page, clause_numbers_in(c.text)))
            blocks.append(f'<div class="{cls}" id="{html.escape(c.ref_id or "")}">'
                          f'<span class="cite">{cite}</span>'
                          f'<div class="body">{html.escape(c.text)}</div></div>')
        title = html.escape(chunks[0].title or src)
        return _page(f'<div class="col results"><h2>{title}</h2>'
                     f'<div class="muted">{len(chunks)} фрагментов</div>'
                     f'<div style="margin-top:16px;">{"".join(blocks)}</div></div>')
```

Add the import for `clause_numbers_in` at the top of the file:

```python
from service.structure import clause_numbers_in
```

Add the `.current` style to `integrations/legal/assets/app.css`:

```css
.hit.current { background: #fff6e6; border-left-color: var(--navy); }
```

Wire Task 8's button to it — in `_render_hit`, replace the plain `Открыть` button with:

```python
            f'<div class="acts">'
            f'<a href="/legal/doc?src={html.escape((hit["doc_id"] or "").split("#")[0])}'
            f'&part={html.escape(hit["doc_id"] or "")}"><button>Открыть</button></a>'
            f'<button>Скопировать</button><button>Вставить в проект</button></div>'
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_document_view.py tests/test_search_ui.py -q`
Expected: PASS, 11 passed

- [ ] **Step 5: Commit**

```bash
git add integrations/legal/webapp.py integrations/legal/assets/app.css tests/test_document_view.py
git commit -m "feat(legal): follow a citation into the document, anchored at the cited part"
```

---

### Task 10: Assemble the buffer into a DOCX draft (spec §4.3)

**Files:**
- Modify: `integrations/legal/webapp.py`
- Test: `tests/test_draft_export.py`

- [ ] **Step 1: Write the failing test**

```python
"""The buffer's payoff: collected wordings leave as a document a lawyer can edit."""
from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app
from service.rag import build_index

DOCS = [{"text": "1. Предметом договора является залог товаров в обороте.",
         "kind": "pledge", "ref_id": "z1.pdf#p2.1", "title": "Договор залога № 88", "page": 2}]


def _client():
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(DOCS))
    return TestClient(app)


def test_adding_a_part_shows_it_in_the_buffer():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    assert "залог товаров в обороте" in c.get("/legal/buffer").text


def test_buffer_export_returns_a_docx():
    c = _client()
    c.post("/legal/buffer/add", data={"doc_id": "z1.pdf#p2.1"})
    r = c.get("/legal/buffer/export")
    assert r.status_code == 200
    assert "wordprocessingml" in r.headers["content-type"]
    assert len(r.content) > 0


def test_exporting_an_empty_buffer_is_a_clear_error_not_a_blank_file():
    assert _client().get("/legal/buffer/export").status_code == 400


def test_adding_an_unknown_part_is_rejected():
    assert _client().post("/legal/buffer/add", data={"doc_id": "nope"}).status_code == 404
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_draft_export.py -q`
Expected: FAIL — 404 on `/legal/buffer/add`

- [ ] **Step 3a: Add a draft builder — the existing one cannot be reused**

`build_docx(result: dict)` in `integrations/legal/docx_export.py` takes a single analysis dict and
hardcodes the heading "Отчёт по рискам и условиям". A draft is a different document, so it gets its
own builder rather than a flag that makes the risk report pretend to be something else.

Append to `integrations/legal/docx_export.py`:

```python
def build_draft_docx(title: str, body: str) -> bytes:
    """A draft assembled from collected formulations. Separate from build_docx, which renders the
    risk report: the two documents share nothing but the library, and merging them behind a flag
    would make both harder to change."""
    import io

    from docx import Document                            # lazy: only when exporting

    d = Document()
    d.add_heading(title, level=0)
    d.add_paragraph("Проект. Требует проверки юристом.")
    for block in (body or "").split("\n\n"):
        if block.strip():
            d.add_paragraph(block.strip())
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
```

- [ ] **Step 3b: Write the route implementation**

Add to `integrations/legal/webapp.py`, imports first:

```python
from integrations.legal.buffer import FormulationBuffer
from integrations.legal.docx_export import build_draft_docx
```

Then inside `create_legal_app`, after `app.state.index = idx`:

```python
    # Per-process buffer. Single-team appliance: one shared collection is the honest scope, and a
    # per-user one needs a session store this deployment does not have yet.
    app.state.buffer = FormulationBuffer()

    def _find_part(doc_id):
        return next((c for c in getattr(app.state.index, "chunks", []) if c.ref_id == doc_id), None)

    @app.post("/legal/buffer/add")
    def buffer_add(doc_id: str = Form(...)):
        chunk = _find_part(doc_id)
        if chunk is None:
            raise HTTPException(status_code=404, detail="фрагмент не найден")
        app.state.buffer.add({"doc_id": chunk.ref_id, "title": chunk.title, "page": chunk.page,
                              "clause_nums": clause_numbers_in(chunk.text), "text": chunk.text})
        st.log("buffer_add", chunk.ref_id)
        return RedirectResponse("/legal/buffer", status_code=303)

    @app.get("/legal/buffer", response_class=HTMLResponse)
    def buffer_view():
        items = app.state.buffer.items()
        blocks = "".join(
            f'<div class="hit"><span class="cite">'
            f'{html.escape(format_citation(i["title"], i["page"], i["clause_nums"]))}</span>'
            f'<div class="body">{html.escape(i["text"])}</div></div>' for i in items)
        action = ('<a href="/legal/buffer/export"><button>Выгрузить DOCX</button></a>'
                  if items else '<div class="muted">Буфер пуст.</div>')
        return _page(f'<div class="col results"><h2>Проект документа</h2>{blocks}{action}</div>')

    @app.get("/legal/buffer/export")
    def buffer_export():
        items = app.state.buffer.items()
        if not items:
            raise HTTPException(status_code=400, detail="буфер пуст")
        data = build_draft_docx("Проект документа", app.state.buffer.assemble())
        st.log("buffer_export", f"{len(items)} фрагментов")
        return Response(content=data,
                        media_type="application/vnd.openxmlformats-officedocument."
                                   "wordprocessingml.document",
                        headers={"Content-Disposition": 'attachment; filename="draft.docx"'})
```

Wire the search button — in `_render_hit`, replace the plain `Вставить в проект` button with:

```python
            f'<form method="post" action="/legal/buffer/add" style="display:inline">'
            f'<input type="hidden" name="doc_id" value="{html.escape(hit["doc_id"] or "")}">'
            f'<button type="submit">Вставить в проект</button></form>'
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_draft_export.py -q`
Expected: PASS, 4 passed

- [ ] **Step 5: Commit**

```bash
git add integrations/legal/webapp.py integrations/legal/docx_export.py tests/test_draft_export.py
git commit -m "feat(legal): collect formulations and export them as a DOCX draft with citations"
```

---

### Task 11: Correct the commercial proposal

The ТКП promises judge analytics and case files the customer said they do not need. Leaving it uncorrected sets expectations the product will not meet.

**Files:**
- Modify: `docs/presentations/2026-07-23-legal-firm-commercial-proposal.md`

- [ ] **Step 1: Rewrite §2 to the customer's own words**

Replace the six numbered tasks in "Понимание задач Заказчика" with:

```markdown
1. Поиск по накопленному архиву договоров и документов холдинга с проверяемыми ссылками.
2. Анализ и подготовка договоров различных видов, доп. соглашений, протоколов разногласий.
3. Выявление рисков в проектах документов до подписания.
4. Подготовка претензий и исков.
5. Анализ налоговых последствий планируемых действий.
6. Работа с банками (кредитные соглашения, залоги, поручительства), лизинговыми и страховыми
   компаниями.
7. Исключение передачи конфиденциальных материалов во внешние сервисы.
```

- [ ] **Step 2: Replace §4.4**

Delete "Аналитика по судьям" entirely and put in its place:

```markdown
**4.4. Повторное использование формулировок.** Поиск по архиву возвращает конкретный пункт ранее
согласованного документа со ссылкой на источник, что позволяет переиспользовать проверенные
формулировки вместо написания с нуля.
```

- [ ] **Step 3: Correct §4.2 and §4.3 wording**

Replace "дел" with "документов и сделок" throughout §4.2 and §4.3; in §4.3 replace the case card
fields (номер, суд, судья, инстанция) with: вид документа, стороны, предмет, суммы, сроки, статус.

- [ ] **Step 4: Verify no litigation promises remain**

Run: `grep -niE "судья|судей|судебн|инстанц" docs/presentations/2026-07-23-legal-firm-commercial-proposal.md`
Expected: no matches outside §9's disclaimer

- [ ] **Step 5: Commit**

```bash
git add docs/presentations/2026-07-23-legal-firm-commercial-proposal.md
git commit -m "docs(ткп): remove judge analytics the customer said they do not need"
```

---

## Verification

After Task 11:

```bash
python -m pytest -q                                  # all green
python -m pytest tests/test_layering.py -q           # engine still tenant-agnostic
python -m bench run --suites retrieval --repeats 3   # VERDICT: UNCHANGED, exit 0
python -m spike.chunk_granularity_eval               # grounding unchanged vs 0.812 baseline
```

The last one matters: Tasks 1–2 touch the retrieval path, and grounding is the metric the whole
design rests on. A drop there invalidates the premise, not just the code.
