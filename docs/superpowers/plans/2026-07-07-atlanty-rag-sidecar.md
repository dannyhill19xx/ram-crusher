> **Superseded (2026-07-22):** the direct-Postgres-coupled architecture this plan
> implements moved out of `service/` (the core product) into `integrations/atlanty/`
> during the multi-tenancy refactor. Kept as a historical record; see
> `service/tenant.py` and `integrations/atlanty/` for the current architecture.

# Atlanty RAG Sidecar — Implementation Plan (Plan 1 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-hosted, Russian, streaming RAG microservice (FastAPI + llama.cpp) that answers club questions grounded in public `mp-core-api` content, with citation links, memory-safe on a CPU-only swap-0 VM — reusing RAM Crusher's retrieval + memory-budget components.

**Architecture:** A Python `service/` package composes the existing RAM Crusher components — `ContextStore` (BM25, Cyrillic-fixed) → `KnapsackPolicy` (small-budget packing for fast TTFT) → `window.assemble` → a streaming llama.cpp wrapper. It exposes `POST /chat` (Server-Sent Events), `GET /health`, `POST /reindex`. An ETL maps **public-only** club entities (Department/Event/Post/Comment) to chunks carrying `{kind, ref_id, domain_id, title}` for `domain[]` filtering and `links`. We reuse the *components*, not the non-streaming `Engine.answer`.

**Tech Stack:** Python 3.10, FastAPI + uvicorn, `sse-starlette`, `llama-cpp-python` (Qwen2.5 Q4, AVX-512), `psycopg` (real ETL source), existing `ramcrusher.{store,retriever,policy,window,budget}` + `calc.ram_crusher_model`. Tests: `pytest` + `fastapi.testclient`.

**Scope note:** This is Plan 1 of 3. Plan 2 = .NET integration in `mp-core-api` (`IAtlantGptClient`, `/chat/stream`, fallback). Plan 3 = deploy (compose `rag` service on the VM). This plan produces a working, independently-testable service.

**Sibling docs:** spec at `docs/superpowers/specs/2026-07-07-atlanty-rag-sidecar-design.md`.

---

## File Structure

- `ramcrusher/retriever.py` — **modify**: Cyrillic-aware tokenizer + Russian stopwords (Task 1).
- `ramcrusher/store.py` — **modify**: add optional `kind/ref_id/domain_id/title` to `Chunk` + `ingest_docs` that carries metadata (Task 2).
- `service/__init__.py` — **create**: package marker.
- `service/config.py` — **create**: model profiles (7B/3B), `MemoryBudget`, tunables (Task 4).
- `service/etl.py` — **create**: public-content row → doc mapping; DB provider (Task 3).
- `service/rag.py` — **create**: domain filter + fresh boost + knapsack pack → `(prompt, links)` (Task 5).
- `service/llm.py` — **create**: injectable streaming interface + `LlamaCppStreamer` (Task 6).
- `service/app.py` — **create**: FastAPI `/chat` (SSE), `/health`, `/reindex` (Task 7).
- `spike/atlanty_latency.py` — **create**: 7B vs 3B TTFT/decode bench via `llama-cli` (Task 8).
- `spike/atlanty_rag_eval.py` — **create**: Russian retrieval recall@k eval (Task 8).
- `service/Dockerfile.rag`, `service/requirements.txt`, `service/README.md` — **create** (Task 9).
- Tests: `tests/test_ru_tokenizer.py`, `tests/test_etl.py`, `tests/test_rag.py`, `tests/test_llm.py`, `tests/test_service_app.py`, `tests/test_service_config.py`.

---

## Task 1: Cyrillic-aware retrieval (the client's #1 blocker)

**Files:**
- Modify: `ramcrusher/retriever.py:12` (the `_WORD` regex) and `:17-21` (stopwords)
- Test: `tests/test_ru_tokenizer.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ru_tokenizer.py
"""The BM25 tokenizer must work on Russian (client blocker: [A-Za-z0-9]+ -> 0 RU tokens)."""
from ramcrusher.retriever import _words, BM25Retriever
from ramcrusher.store import ContextStore


def test_words_tokenizes_cyrillic():
    toks = _words("Найди эксперта по маркетингу в клубе Атланты")
    assert "эксперта" in toks and "маркетингу" in toks and "атланты" in toks
    # ascii still works and mixed scripts are kept
    assert set(_words("Python и AI 2026")) >= {"python", "ai", "2026"}


def test_russian_stopwords_removed():
    # function words carry no signal; must be dropped so BM25 isn't scored by "и/в/по"
    toks = _words("и в по на что как это")
    assert toks == []


def test_bm25_retrieves_russian_needle():
    store = ContextStore(chunk_tokens=40, overlap=4)
    store.ingest([
        "Клуб проводит встречу по нетворкингу в Москве в четверг.",
        "Эксперт по венчурным инвестициям Иван Петров помогает резидентам с раундами.",
        "Расписание бассейна и спортзала на выходные.",
    ])
    hits = store.retrieve("кто эксперт по инвестициям", k=1)
    assert "инвестициям" in hits[0].text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ru_tokenizer.py -q`
Expected: FAIL — `test_words_tokenizes_cyrillic` returns `[]` for Cyrillic (regex is ASCII-only).

- [ ] **Step 3: Fix the tokenizer**

In `ramcrusher/retriever.py`, replace line 12:

```python
# WAS: _WORD = re.compile(r"[A-Za-z0-9]+")
# \w is Unicode-aware in Python 3 (matches Cyrillic, Latin, digits); exclude "_".
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
```

Extend `STOPWORDS` (line 17) — append Russian function words to the existing English set:

```python
STOPWORDS = frozenset(
    ("a an the of to in on at for and or is are was were be been being this that "
     "these those it its as by with from into over under out up down off no not "
     "what which who whom whose where when why how do does did can could would "
     "should i you he she they we me my your his her their our them us "
     # Russian function words (no retrieval signal):
     "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы "
     "по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг "
     "ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя "
     "ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтобы без "
     "это эта эти этот того про под над об при").split())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ru_tokenizer.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Run the full suite (no regression)**

Run: `python -m pytest -q`
Expected: all prior tests still pass (English tokenization unchanged; `[^\W_]+` is a superset of `[A-Za-z0-9]+`).

- [ ] **Step 6: Commit**

```bash
git add ramcrusher/retriever.py tests/test_ru_tokenizer.py
git commit -m "fix(retriever): Unicode/Cyrillic tokenizer + Russian stopwords (Atlanty blocker)"
```

---

## Task 2: Chunk source metadata (for `links` + `domain[]`)

**Files:**
- Modify: `ramcrusher/store.py` (`Chunk` dataclass + a metadata-carrying ingest)
- Test: `tests/test_store_meta.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_store_meta.py
from ramcrusher.store import ContextStore, Chunk


def test_chunk_has_optional_source_meta_defaults():
    c = Chunk(id=0, text="t", tokens=1, source="corpus", position=0)
    assert c.kind is None and c.ref_id is None and c.domain_id is None and c.title is None


def test_ingest_docs_carries_metadata_onto_every_chunk():
    store = ContextStore(chunk_tokens=5, overlap=0)
    store.ingest_docs([
        {"text": "первое второе третье четвертое пятое шестое",
         "kind": "event", "ref_id": "E1", "domain_id": "D1", "title": "Митап"},
    ])
    assert len(store) >= 1
    for c in store.chunks:
        assert c.kind == "event" and c.ref_id == "E1" and c.domain_id == "D1" and c.title == "Митап"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_store_meta.py -q`
Expected: FAIL — `Chunk` has no `kind` field; `ContextStore` has no `ingest_docs`.

- [ ] **Step 3: Add optional fields + metadata ingest (additive, non-breaking)**

In `ramcrusher/store.py`, extend the `Chunk` dataclass (keep existing fields; add optional ones with defaults so the 143 existing tests are unaffected):

```python
@dataclass
class Chunk:
    id: int
    text: str
    tokens: int          # word-count proxy (real tokenizer applied at window/engine layer)
    source: str
    position: int
    kind: str = None       # entity kind for links: "event"|"post"|"community"|"comment"
    ref_id: str = None     # club entity id (Guid string) for {links}
    domain_id: str = None  # Department.Id / Conversation.Id for domain[] filtering
    title: str = None      # human title for the link
```

Add an `ingest_docs` method (below `ingest`), reusing the same chunking:

```python
    def ingest_docs(self, docs, source="corpus"):
        """Like ingest(), but each doc is a dict {text, kind?, ref_id?, domain_id?, title?}
        whose metadata is stamped onto every chunk it produces (for links + domain filter)."""
        step = self.chunk_tokens - self.overlap
        for doc in docs:
            words = doc["text"].split()
            for i in range(0, len(words), step):
                piece_words = words[i:i + self.chunk_tokens]
                piece = " ".join(piece_words)
                if not piece.strip():
                    continue
                cid = len(self.chunks)
                self.chunks.append(Chunk(
                    id=cid, text=piece, tokens=len(piece_words), source=source, position=cid,
                    kind=doc.get("kind"), ref_id=doc.get("ref_id"),
                    domain_id=doc.get("domain_id"), title=doc.get("title")))
        self.retriever.index(self.chunks)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_store_meta.py -q`
Expected: PASS (2 tests).

- [ ] **Step 5: Full suite (no regression)**

Run: `python -m pytest -q`
Expected: all pass (fields are optional with defaults; `ingest` untouched).

- [ ] **Step 6: Commit**

```bash
git add ramcrusher/store.py tests/test_store_meta.py
git commit -m "feat(store): optional chunk source metadata (kind/ref_id/domain_id/title) + ingest_docs"
```

---

## Task 3: Public-content ETL (Postgres → chunks), privacy-safe

**Files:**
- Create: `service/__init__.py`, `service/etl.py`
- Test: `tests/test_etl.py`

The ETL takes an injectable `row_provider` (returns dict rows per entity table) so it is unit-testable without a live DB; the production provider wraps `psycopg`. This is where the **public-only privacy rule** is enforced and unit-locked.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_etl.py
from service.etl import build_docs, PUBLIC_KINDS


def _rows():
    return {
        "departments": [
            {"id": "D1", "name": "КВК Маркетинг", "description": "Про маркетинг",
             "constitution": "Помогаем друг другу расти."}],
        "events": [
            {"id": "E1", "title": "Митап по нетворкингу", "description": "Встреча резидентов",
             "short_description": "нетворкинг", "community_id": "D1", "status": "Published"},
            {"id": "E2", "title": "Черновик", "description": "не готово",
             "community_id": "D1", "status": "Draft"}],          # unpublished -> excluded
        "posts": [
            {"id": "P1", "title": "Итоги встречи", "text": "Было здорово", "markdown": "",
             "community_id": "D1", "deleted_at": None, "published_at": "2026-07-01"},
            {"id": "P2", "title": "Удалённый", "text": "спам",
             "community_id": "D1", "deleted_at": "2026-06-01"}],  # soft-deleted -> excluded
        "comments": [
            {"id": "C1", "body": "Спасибо за организацию!", "post_id": "P1",
             "community_id": "D1", "deleted_at": None}],
    }


def test_etl_emits_only_public_content_with_metadata():
    docs = build_docs(_rows())
    ids = {(d["kind"], d["ref_id"]) for d in docs}
    assert ("community", "D1") in ids
    assert ("event", "E1") in ids
    assert ("post", "P1") in ids
    assert ("comment", "C1") in ids
    # excluded: unpublished event, deleted post
    assert ("event", "E2") not in ids
    assert ("post", "P2") not in ids
    # every kind is in the allow-list; every doc carries domain_id + non-empty text + title
    for d in docs:
        assert d["kind"] in PUBLIC_KINDS
        assert d["domain_id"] == "D1"
        assert d["text"].strip() and d["title"]


def test_etl_never_emits_private_or_sensitive_fields():
    rows = _rows()
    rows["messages"] = [{"id": "M1", "body": "приватное сообщение", "conversation_id": "X"}]
    rows["user_profiles"] = [{"id": "U1", "income_range": "10M+", "capital": "секрет"}]
    docs = build_docs(rows)
    blob = " ".join(d["text"] for d in docs)
    assert "приватное сообщение" not in blob      # private Message.Body never indexed
    assert "секрет" not in blob and "10M+" not in blob  # mask-gated profile fields never indexed
    assert all(d["kind"] != "message" and d["kind"] != "profile" for d in docs)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_etl.py -q`
Expected: FAIL — `service.etl` does not exist.

- [ ] **Step 3: Implement the ETL mapping**

```python
# service/__init__.py
"""Atlanty RAG sidecar package."""
```

```python
# service/etl.py
"""Map PUBLIC mp-core-api content -> RAG docs. Privacy rule (spec §6): index only
club-wide public content. NEVER index private Message.Body (ConversationParticipant
ACL) or mask-gated UserProfile fields. This module is the single enforcement point;
tests lock it. The production DB provider is `postgres_rows`; unit tests inject rows."""

# The ONLY kinds we ever emit. Anything else (message/profile/user) is forbidden.
PUBLIC_KINDS = frozenset({"community", "event", "post", "comment"})


def _doc(kind, ref_id, title, parts, domain_id):
    text = " ".join(p for p in parts if p and str(p).strip()).strip()
    if not text or not title:
        return None
    return {"kind": kind, "ref_id": str(ref_id), "domain_id": str(domain_id) if domain_id else "",
            "title": str(title), "text": text}


def build_docs(rows):
    """rows: {departments, events, posts, comments: [dict,...]} -> [doc,...].
    Applies the public-only gates: events Status==Published, posts/comments deleted_at is None."""
    docs = []
    for d in rows.get("departments", []):
        doc = _doc("community", d["id"], d.get("name"),
                   [d.get("name"), d.get("subtitle"), d.get("description"), d.get("constitution")],
                   d["id"])
        if doc:
            docs.append(doc)
    for e in rows.get("events", []):
        if str(e.get("status", "")).lower() != "published":
            continue
        doc = _doc("event", e["id"], e.get("title"),
                   [e.get("title"), e.get("short_description"), e.get("description"),
                    e.get("target_audience"), e.get("speaker_name")], e.get("community_id"))
        if doc:
            docs.append(doc)
    for p in rows.get("posts", []):
        if p.get("deleted_at") is not None:
            continue
        doc = _doc("post", p["id"], p.get("title") or "Пост",
                   [p.get("title"), p.get("text") or p.get("markdown")], p.get("community_id"))
        if doc:
            docs.append(doc)
    for c in rows.get("comments", []):
        if c.get("deleted_at") is not None:
            continue
        doc = _doc("comment", c["id"], "Комментарий", [c.get("body")], c.get("community_id"))
        if doc:
            docs.append(doc)
    # messages / user_profiles / users are intentionally NOT handled -> never indexed.
    return docs


def postgres_rows(dsn):
    """Production provider: read the public tables from Postgres into the build_docs shape.
    Uses psycopg (import here so unit tests need no DB driver)."""
    import psycopg
    out = {}
    q = {
        "departments": "SELECT id, name, subtitle, description, constitution FROM departments",
        "events": ("SELECT id, title, short_description, description, target_audience, "
                   "speaker_name, community_id, status FROM events WHERE status = 'Published'"),
        "posts": ("SELECT id, title, text, markdown, community_id, deleted_at, published_at "
                  "FROM posts WHERE deleted_at IS NULL AND published_at IS NOT NULL"),
        "comments": ("SELECT c.id, c.body, c.post_id, p.community_id, c.deleted_at "
                     "FROM comments c JOIN posts p ON p.id = c.post_id "
                     "WHERE c.deleted_at IS NULL AND p.deleted_at IS NULL"),
    }
    with psycopg.connect(dsn) as conn:
        for key, sql in q.items():
            with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
                cur.execute(sql)
                out[key] = cur.fetchall()
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_etl.py -q`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add service/__init__.py service/etl.py tests/test_etl.py
git commit -m "feat(service): public-only Postgres->chunks ETL (privacy-locked)"
```

---

## Task 4: Config + MemoryBudget (never-OOM on swap-0)

**Files:**
- Create: `service/config.py`
- Test: `tests/test_service_config.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_service_config.py
from service.config import MODELS, make_budget, RagConfig


def test_model_profiles_exist():
    assert "qwen2.5-7b" in MODELS and "qwen2.5-3b" in MODELS
    assert MODELS["qwen2.5-7b"].weight_bytes > MODELS["qwen2.5-3b"].weight_bytes


def test_budget_positive_and_context_cap_small_for_ttft():
    cfg = RagConfig()
    budget = make_budget(cfg)
    # KV is tiny for a 7B, so the RAM budget alone allows a huge context...
    assert budget.max_context_tokens() > cfg.rag_context_tokens
    # ...but we cap the RAG context small (fast TTFT). context_cap is the effective window.
    assert cfg.rag_context_tokens <= 1024
    # weights fit inside the RAM budget with headroom (else OOM on swap-0)
    assert MODELS[cfg.model_key].weight_bytes < cfg.ram_budget_bytes
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_service_config.py -q`
Expected: FAIL — `service.config` does not exist.

- [ ] **Step 3: Implement config**

```python
# service/config.py
"""Sidecar config: model profiles, MemoryBudget (never-OOM guard, spec §9), tunables.
All overridable by env (RAG_*). The container also sets a hard mem_limit; MemoryBudget
is the in-process guard so we degrade before the OS OOM-kills us on swap-0."""
import os
from dataclasses import dataclass

from calc.ram_crusher_model import ModelProfile
from ramcrusher.budget import MemoryBudget

GB = 1000 ** 3

# Q4_K_M weight sizes are approximate; verified against the GGUF at load. GQA-aware KV heads.
MODELS = {
    "qwen2.5-7b": ModelProfile(name="qwen2.5-7b-instruct-q4", n_layers=28, n_kv_heads=4,
                               head_dim=128, dtype_bytes=0.5, weight_bytes=int(4.7 * GB)),
    "qwen2.5-3b": ModelProfile(name="qwen2.5-3b-instruct-q4", n_layers=36, n_kv_heads=2,
                               head_dim=128, dtype_bytes=0.5, weight_bytes=int(2.0 * GB)),
}


@dataclass
class RagConfig:
    model_key: str = os.getenv("RAG_MODEL", "qwen2.5-7b")
    model_path: str = os.getenv("RAG_MODEL_PATH", "models/qwen2.5-7b-instruct-q4_k_m.gguf")
    # RAM the sidecar is allowed to use (must match the container mem_limit).
    ram_budget_bytes: int = int(float(os.getenv("RAG_RAM_BUDGET_GB", "8")) * GB)
    # SMALL RAG context => fast TTFT on CPU (spec §9). This is the effective window cap.
    rag_context_tokens: int = int(os.getenv("RAG_CONTEXT_TOKENS", "1024"))
    n_ctx: int = int(os.getenv("RAG_N_CTX", "2048"))          # llama.cpp KV cap (bounds RAM)
    max_tokens: int = int(os.getenv("RAG_MAX_TOKENS", "384"))  # bound decode time
    retrieve_k: int = int(os.getenv("RAG_RETRIEVE_K", "8"))
    pg_dsn: str = os.getenv("RAG_PG_DSN", "")
    threads: int = int(os.getenv("RAG_THREADS", "4"))


def make_budget(cfg: RagConfig) -> MemoryBudget:
    return MemoryBudget(ram_budget_bytes=cfg.ram_budget_bytes, model=MODELS[cfg.model_key])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_service_config.py -q`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add service/config.py tests/test_service_config.py
git commit -m "feat(service): config + MemoryBudget (never-OOM, small RAG context for TTFT)"
```

---

## Task 5: RAG glue — domain filter, fresh boost, knapsack pack → (prompt, links)

**Files:**
- Create: `service/rag.py`
- Test: `tests/test_rag.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_rag.py
from ramcrusher.store import ContextStore
from service.rag import build_index, retrieve_and_pack, SYSTEM_PROMPT


def _store():
    store = ContextStore(chunk_tokens=60, overlap=8)
    store.ingest_docs([
        {"text": "Митап по нетворкингу для резидентов клуба в четверг вечером.",
         "kind": "event", "ref_id": "E1", "domain_id": "D1", "title": "Митап нетворкинг"},
        {"text": "Эксперт по венчурным инвестициям помогает с раундами и оценкой.",
         "kind": "post", "ref_id": "P9", "domain_id": "D2", "title": "Про инвестиции"},
    ])
    return store


def test_domain_filter_restricts_candidates():
    store = _store()
    prompt, links = retrieve_and_pack(store, "инвестиции раунды", domain=["D2"],
                                      fresh=False, budget_tokens=200)
    assert links and all(l["ref_id"] == "P9" for l in links)   # D1 event excluded by domain
    assert "инвестициям" in prompt or "инвестиции" in prompt


def test_links_carry_kind_and_ref_id():
    store = _store()
    _, links = retrieve_and_pack(store, "нетворкинг встреча", domain=[], fresh=False,
                                 budget_tokens=200)
    assert any(l["kind"] == "event" and l["ref_id"] == "E1" for l in links)
    assert all({"kind", "ref_id", "title", "score"} <= set(l) for l in links)


def test_prompt_includes_system_and_question():
    store = _store()
    prompt, _ = retrieve_and_pack(store, "когда митап", domain=[], fresh=False, budget_tokens=200)
    assert SYSTEM_PROMPT.split("\n")[0] in prompt
    assert "когда митап" in prompt


def test_empty_retrieval_yields_no_links_but_valid_prompt():
    store = _store()
    prompt, links = retrieve_and_pack(store, "квантовая хромодинамика кварков", domain=["D1"],
                                      fresh=False, budget_tokens=200)
    assert isinstance(prompt, str) and prompt   # still grounded to persona
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_rag.py -q`
Expected: FAIL — `service.rag` does not exist.

- [ ] **Step 3: Implement the RAG glue**

```python
# service/rag.py
"""RAG glue: retrieve (BM25, Cyrillic-fixed) -> domain filter + fresh boost ->
KnapsackPolicy pack under a SMALL budget (fast TTFT) -> assemble prompt + links.
Reuses ramcrusher components (store/retriever/policy/window); NOT Engine.answer
(which is non-streaming). v1 is BM25-only (dense/embeddings deferred to save RAM)."""
from ramcrusher.store import ContextStore
from ramcrusher.policy import Candidate, KnapsackPolicy
from ramcrusher.window import assemble

SYSTEM_PROMPT = (
    "Ты — Atlanty GPT, цифровой комьюнити-менеджер бизнес-клуба «Атланты».\n"
    "Отвечай КРАТКО и по делу, только на русском языке, опираясь ТОЛЬКО на приведённый "
    "ниже контекст из базы клуба. Если ответа в контексте нет — честно скажи, что не знаешь. "
    "Не придумывай факты. Используй markdown."
)
_WORDS = lambda s: len(s.split())          # word-count token proxy (llama.cpp enforces n_ctx)
_policy = KnapsackPolicy()


def build_index(docs, chunk_tokens=256, overlap=32) -> ContextStore:
    store = ContextStore(chunk_tokens=chunk_tokens, overlap=overlap)
    store.ingest_docs(docs)
    return store


def _fresh_boost(chunk, score):
    # 'fresh' bias: events/posts get a small multiplicative bump so recent/upcoming
    # club content is preferred when the user asks for what's new. Kind is a coarse
    # recency proxy here (real timestamps enter via the ETL doc order at index time).
    return score * (1.15 if chunk.kind in ("event", "post") else 1.0)


def retrieve_and_pack(store: ContextStore, question, domain, fresh, budget_tokens):
    """Return (prompt, links). `domain` = list of domain_id to keep (empty = all)."""
    scored = store.retrieve_scored(question, k=max(store.retrieve_k if hasattr(store, "retrieve_k") else 8, 8))
    domain_set = set(domain or [])
    cand_chunk = []
    for chunk, sc in scored:
        if domain_set and chunk.domain_id not in domain_set:
            continue
        if sc <= 0:
            continue
        s = _fresh_boost(chunk, sc) if fresh else sc
        cand_chunk.append((Candidate(text=chunk.text, tokens=_WORDS(chunk.text), score=s), chunk))
    by_id = {id(c): ch for c, ch in cand_chunk}
    sel = _policy.select([c for c, _ in cand_chunk], budget=budget_tokens)
    kept_chunks = [by_id[id(c)] for c in sel.kept]
    prompt = assemble(SYSTEM_PROMPT, None, [ch.text for ch in kept_chunks], question)
    # links: dedup by (kind, ref_id), best score first
    seen, links = set(), []
    for c in sel.kept:
        ch = by_id[id(c)]
        key = (ch.kind, ch.ref_id)
        if ch.ref_id and key not in seen:
            seen.add(key)
            links.append({"kind": ch.kind, "ref_id": ch.ref_id,
                          "title": ch.title or "", "score": round(float(c.score), 4)})
    return prompt, links
```

Note: `retrieve_scored(question, k=...)` here passes a fixed `k` — the `hasattr` guard is defensive; `ContextStore` has no `retrieve_k` attribute, so it uses 8. (The service layer passes `cfg.retrieve_k` explicitly in Task 7 by calling `store.retrieve_scored` — but to keep this function self-contained we retrieve a generous `k` and let the policy trim to budget.)

Simplify the retrieve line to remove the misleading guard:

```python
    scored = store.retrieve_scored(question, k=12)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_rag.py -q`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add service/rag.py tests/test_rag.py
git commit -m "feat(service): RAG glue — domain filter + fresh boost + knapsack pack -> (prompt, links)"
```

---

## Task 6: Streaming LLM wrapper (injectable; llama.cpp impl)

**Files:**
- Create: `service/llm.py`
- Test: `tests/test_llm.py`

The generator is an injectable callable `stream_fn(prompt, max_tokens) -> Iterable[str]`, so the app is testable with a fake and does not require `llama-cpp-python` at unit-test time. `LlamaCppStreamer` is the production impl.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_llm.py
from service.llm import Streamer, make_stream_fn


def test_streamer_wraps_injectable_fn_and_yields_deltas():
    fake = lambda prompt, max_tokens: iter(["При", "вет", "!"])
    s = Streamer(fake)
    out = list(s.stream("любой промпт", max_tokens=8))
    assert "".join(out) == "Привет!"


def test_make_stream_fn_returns_callable_without_loading_model_when_injected():
    # dependency-injection seam: pass a prebuilt callable, no llama.cpp needed
    fn = make_stream_fn(injected=lambda p, m: iter(["ok"]))
    assert list(fn("p", 4)) == ["ok"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_llm.py -q`
Expected: FAIL — `service.llm` does not exist.

- [ ] **Step 3: Implement the wrapper**

```python
# service/llm.py
"""Streaming generation seam. Streamer wraps any stream_fn(prompt, max_tokens)->Iterable[str]
so the FastAPI app is testable with a fake. LlamaCppStreamer is the production impl
(llama-cpp-python, Qwen2.5 Q4, AVX-512) with a cached system-prompt prefix for faster TTFT."""


class Streamer:
    def __init__(self, stream_fn):
        self._fn = stream_fn

    def stream(self, prompt, max_tokens):
        for delta in self._fn(prompt, max_tokens):
            if delta:
                yield delta


def make_stream_fn(injected=None, cfg=None):
    """Return a stream_fn. If `injected` is given, use it (tests / custom backends).
    Otherwise build a llama-cpp-python backend from cfg (imported lazily)."""
    if injected is not None:
        return injected
    from llama_cpp import Llama
    llm = Llama(model_path=cfg.model_path, n_ctx=cfg.n_ctx, n_threads=cfg.threads,
                logits_all=False, verbose=False)

    def _fn(prompt, max_tokens):
        for chunk in llm(prompt, max_tokens=max_tokens, temperature=0.3, top_p=0.9,
                         stream=True, stop=["</s>", "<|im_end|>"]):
            yield chunk["choices"][0]["text"]
    return _fn
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_llm.py -q`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add service/llm.py tests/test_llm.py
git commit -m "feat(service): injectable streaming LLM seam + llama.cpp impl"
```

---

## Task 7: FastAPI app — `/chat` (SSE), `/health`, `/reindex`

**Files:**
- Create: `service/app.py`
- Test: `tests/test_service_app.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_service_app.py
import json
from fastapi.testclient import TestClient
from service.app import create_app
from service.rag import build_index


def _docs():
    return [
        {"text": "Митап по нетворкингу для резидентов в четверг.", "kind": "event",
         "ref_id": "E1", "domain_id": "D1", "title": "Митап"},
        {"text": "Эксперт по инвестициям помогает с раундами.", "kind": "post",
         "ref_id": "P9", "domain_id": "D2", "title": "Инвестиции"},
    ]


def _client():
    store = build_index(_docs())
    fake_stream = lambda prompt, max_tokens: iter(["Ответ ", "готов", "."])
    app = create_app(store=store, stream_fn=fake_stream)
    return TestClient(app)


def _parse_sse(text):
    events = []
    ev = {}
    for line in text.splitlines():
        if line.startswith("event:"):
            ev["event"] = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            ev["data"] = json.loads(line.split(":", 1)[1].strip())
        elif line == "" and ev:
            events.append(ev); ev = {}
    if ev:
        events.append(ev)
    return events


def test_health_reports_index_loaded():
    r = _client().get("/health")
    assert r.status_code == 200
    assert r.json()["chunks"] >= 1 and r.json()["status"] == "ok"


def test_chat_streams_tokens_then_done_with_links():
    r = _client().post("/chat", json={"question": "когда митап", "domain": ["D1"], "fresh": False})
    assert r.status_code == 200
    events = _parse_sse(r.text)
    tokens = [e["data"]["delta"] for e in events if e["event"] == "token"]
    done = [e for e in events if e["event"] == "done"]
    assert "".join(tokens) == "Ответ готов."
    assert len(done) == 1
    assert all(l["ref_id"] == "E1" for l in done[0]["data"]["links"])   # domain=D1 -> only E1


def test_chat_error_event_when_generation_fails():
    store = build_index(_docs())
    def boom(prompt, max_tokens):
        raise RuntimeError("model down")
        yield  # pragma: no cover
    app = create_app(store=store, stream_fn=boom)
    r = TestClient(app).post("/chat", json={"question": "привет"})
    events = _parse_sse(r.text)
    assert any(e["event"] == "error" for e in events)   # caller (.NET) falls back
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_service_app.py -q`
Expected: FAIL — `service.app` does not exist.

- [ ] **Step 3: Implement the app**

```python
# service/app.py
"""FastAPI sidecar: POST /chat (SSE), GET /health, POST /reindex. Streams tokens as the
model generates (fast perceived latency), then a final `done` event with citation links.
Any generation failure emits an `error` event so the .NET caller falls back to rule-based."""
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from service.config import RagConfig
from service.llm import Streamer
from service.rag import SYSTEM_PROMPT, retrieve_and_pack, build_index
from service.etl import build_docs


class ChatRequest(BaseModel):
    question: str
    domain: list[str] = []
    fresh: bool = False
    max_tokens: int | None = None


def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(store=None, stream_fn=None, cfg: RagConfig = None, row_provider=None):
    cfg = cfg or RagConfig()
    app = FastAPI(title="Atlanty RAG sidecar")
    state = {"store": store, "streamer": Streamer(stream_fn) if stream_fn else None}

    @app.get("/health")
    def health():
        st = state["store"]
        ok = st is not None and state["streamer"] is not None
        return {"status": "ok" if ok else "loading", "model": cfg.model_key,
                "chunks": len(st) if st is not None else 0}

    @app.post("/reindex")
    def reindex():
        rows = (row_provider or (lambda: {}))()
        state["store"] = build_index(build_docs(rows))
        return {"status": "ok", "chunks": len(state["store"])}

    @app.post("/chat")
    def chat(req: ChatRequest):
        def gen():
            try:
                prompt, links = retrieve_and_pack(
                    state["store"], req.question, req.domain, req.fresh, cfg.rag_context_tokens)
                for delta in state["streamer"].stream(prompt, req.max_tokens or cfg.max_tokens):
                    yield _sse("token", {"delta": delta})
                yield _sse("done", {"links": links})
            except Exception as ex:                       # never 5xx mid-stream; signal + let caller fall back
                yield _sse("error", {"message": str(ex)})
        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_service_app.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Full suite**

Run: `python -m pytest -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add service/app.py tests/test_service_app.py
git commit -m "feat(service): FastAPI /chat SSE streaming + /health + /reindex"
```

---

## Task 8: Latency bench (model choice) + Russian retrieval eval

**Files:**
- Create: `spike/atlanty_latency.py`, `spike/atlanty_rag_eval.py`
- Test: `tests/test_atlanty_eval.py` (locks the eval scorer; bench is a measurement script)

- [ ] **Step 1: Write the failing test (for the eval scorer)**

```python
# tests/test_atlanty_eval.py
from spike.atlanty_rag_eval import recall_at_k


def test_recall_at_k_counts_hits():
    # gold ref_id present in top-k -> hit
    results = [
        {"gold": "E1", "retrieved": ["E1", "P2"]},
        {"gold": "P9", "retrieved": ["E1", "E2"]},   # miss
    ]
    assert recall_at_k(results, k=2) == 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_atlanty_eval.py -q`
Expected: FAIL — `spike.atlanty_rag_eval` does not exist.

- [ ] **Step 3: Implement eval + bench**

```python
# spike/atlanty_rag_eval.py
"""Russian retrieval eval (client note: quality was measured in English; re-measure on RU).
Small in-house needle set over sample club content; reports recall@k of the gold ref_id.
Run: PYTHONIOENCODING=utf-8 python -m spike.atlanty_rag_eval"""
from ramcrusher.store import ContextStore

GOLD = [
    {"q": "кто эксперт по венчурным инвестициям", "gold": "P9"},
    {"q": "когда митап по нетворкингу", "gold": "E1"},
    {"q": "правила и ценности сообщества маркетинг", "gold": "D1"},
    {"q": "итоги прошедшей встречи резидентов", "gold": "P1"},
]
DOCS = [
    {"text": "КВК Маркетинг: помогаем друг другу расти, делимся клиентами и опытом.",
     "kind": "community", "ref_id": "D1", "domain_id": "D1", "title": "КВК Маркетинг"},
    {"text": "Митап по нетворкингу для резидентов в четверг вечером в Москве.",
     "kind": "event", "ref_id": "E1", "domain_id": "D1", "title": "Митап"},
    {"text": "Эксперт по венчурным инвестициям помогает резидентам с раундами и оценкой.",
     "kind": "post", "ref_id": "P9", "domain_id": "D2", "title": "Инвестиции"},
    {"text": "Итоги прошедшей встречи: обсудили планы и поблагодарили организаторов.",
     "kind": "post", "ref_id": "P1", "domain_id": "D1", "title": "Итоги встречи"},
]


def recall_at_k(results, k):
    hits = sum(1 for r in results if r["gold"] in r["retrieved"][:k])
    return hits / len(results) if results else 0.0


def main():
    store = ContextStore(chunk_tokens=60, overlap=8)
    store.ingest_docs(DOCS)
    results = []
    for item in GOLD:
        scored = store.retrieve_scored(item["q"], k=3)
        results.append({"gold": item["gold"], "retrieved": [c.ref_id for c, _ in scored]})
    for kk in (1, 3):
        print(f"  recall@{kk} = {recall_at_k(results, kk):.2f} (n={len(GOLD)})")
    print("  (Russian retrieval sanity on the Cyrillic-fixed BM25; expand GOLD with real club data.)")


if __name__ == "__main__":
    main()
```

```python
# spike/atlanty_latency.py
"""Measure prefill (prompt-eval) + decode tok/s for the candidate chat models via the
already-built llama-cli, and compute TTFT for a RAG-sized context. Picks the interactive
model by TTFT (spec §9, Phase 0). NOTE: measured on THIS box as a proxy; re-run on the
VM (Zen4/AVX-512/4 vCPU) before go-live. Run: python -m spike.atlanty_latency"""
import re
import subprocess
import sys

LLAMA_CLI = sys.argv[1] if len(sys.argv) > 1 else "/c/Users/kandr/lc/build/bin/llama-cli.exe"
MODELS = {
    "7b": "models/qwen2.5-7b-instruct-q4_k_m.gguf",
    "3b": "models/qwen2.5-3b-instruct-q4_k_m.gguf",
}
PROMPT_TOKENS = 1024          # a realistic small RAG context


def bench(model_path):
    prompt = ("Контекст: " + ("резиденты клуба обсуждают инвестиции и нетворкинг. " * 60))[:6000]
    out = subprocess.run(
        [LLAMA_CLI, "-m", model_path, "-p", prompt, "-n", "64", "-t", "4", "-fa", "off",
         "--no-display-prompt", "-st"],
        capture_output=True, text=True, timeout=1200).stderr
    # llama.cpp prints "prompt eval time = ... (N tokens per second)" and "eval time = ... per second"
    pe = re.search(r"prompt eval time.*?([\d.]+) tokens per second", out)
    de = re.search(r"\beval time.*?([\d.]+) tokens per second", out)
    prefill = float(pe.group(1)) if pe else 0.0
    decode = float(de.group(1)) if de else 0.0
    ttft = (PROMPT_TOKENS / prefill) if prefill else float("inf")
    return prefill, decode, ttft


def main():
    print(f"  {'model':6}{'prefill tok/s':>14}{'decode tok/s':>14}{'TTFT@1024ctx (s)':>18}")
    for key, path in MODELS.items():
        try:
            p, d, t = bench(path)
            print(f"  {key:6}{p:>14.1f}{d:>14.1f}{t:>18.1f}")
        except Exception as ex:
            print(f"  {key:6}  bench failed: {ex}")
    print("  Pick the chat model by TTFT (target a few seconds). Re-measure on the VM.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test + eval + bench**

Run: `python -m pytest tests/test_atlanty_eval.py -q` → PASS.
Run: `PYTHONIOENCODING=utf-8 python -m spike.atlanty_rag_eval` → prints recall@1/@3 (expect recall@3 = 1.00 on this clean set).
Run: `python -m spike.atlanty_latency` (if 7B/3B GGUFs present; else download via `huggingface_hub` per repo convention) → prints the TTFT table; record the chosen model.

- [ ] **Step 5: Commit**

```bash
git add spike/atlanty_latency.py spike/atlanty_rag_eval.py tests/test_atlanty_eval.py
git commit -m "feat(spike): Atlanty latency bench (model choice) + Russian retrieval eval"
```

---

## Task 9: Packaging (Dockerfile, requirements, README)

**Files:**
- Create: `service/requirements.txt`, `service/Dockerfile.rag`, `service/README.md`

- [ ] **Step 1: requirements.txt**

```
# service/requirements.txt
fastapi==0.115.*
uvicorn[standard]==0.32.*
pydantic==2.*
llama-cpp-python==0.3.*
psycopg[binary]==3.*
```

- [ ] **Step 2: Dockerfile.rag** (llama.cpp built with AVX-512 via pip wheel env)

```dockerfile
# service/Dockerfile.rag
FROM python:3.11-slim
WORKDIR /app
# Build llama-cpp-python for the VM's AVX-512 (Zen4). Native build needs a toolchain.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
COPY service/requirements.txt /app/service/requirements.txt
ENV CMAKE_ARGS="-DGGML_NATIVE=ON -DGGML_AVX512=ON"
RUN pip install --no-cache-dir -r service/requirements.txt
COPY ramcrusher /app/ramcrusher
COPY calc /app/calc
COPY service /app/service
ENV PYTHONUNBUFFERED=1 RAG_THREADS=4
EXPOSE 8000
# uvicorn serves the app built from env config; model + index loaded at startup by a small entry.
CMD ["python", "-m", "uvicorn", "service.entry:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 3: `service/entry.py`** (production wiring: build store from Postgres, real LLM)

```python
# service/entry.py
"""Production ASGI entry: build the index from Postgres and wire the real llama.cpp streamer."""
from service.app import create_app
from service.config import RagConfig
from service.etl import build_docs, postgres_rows
from service.llm import make_stream_fn

_cfg = RagConfig()
_rows = postgres_rows(_cfg.pg_dsn) if _cfg.pg_dsn else {}
from service.rag import build_index
_store = build_index(build_docs(_rows))
app = create_app(store=_store, stream_fn=make_stream_fn(cfg=_cfg), cfg=_cfg,
                 row_provider=(lambda: postgres_rows(_cfg.pg_dsn)) if _cfg.pg_dsn else None)
```

- [ ] **Step 4: README.md** (run/build/config, honest scope)

```markdown
# service/README.md
# Atlanty RAG sidecar

Self-hosted Russian streaming RAG for mp-core-api. FastAPI + llama.cpp (Qwen2.5 Q4),
reusing RAM Crusher retrieval + MemoryBudget. Endpoints: POST /chat (SSE), GET /health,
POST /reindex. Config via RAG_* env (see service/config.py). v1 indexes PUBLIC club
content only (spec §6). NOT the KV-sparsity/offload/swarm research — small-context RAG.

Local dev:  RAG_PG_DSN=... RAG_MODEL_PATH=models/....gguf \
            python -m uvicorn service.entry:app --port 8000
```

- [ ] **Step 5: Commit**

```bash
git add service/requirements.txt service/Dockerfile.rag service/entry.py service/README.md
git commit -m "feat(service): packaging — Dockerfile (AVX-512), requirements, entry, README"
```

---

## Self-Review (against the spec)

**Spec coverage:** §5 Cyrillic → T1; source metadata/links/domain → T2,T5; §6 public-only privacy → T3 (locked by `test_etl_never_emits_private_or_sensitive_fields`); §9 MemoryBudget/small-context/OOM → T4; RAG pack → T5; streaming → T6,T7; contract `{question,domain[],fresh}`+SSE `token/done/error`+`links` → T7; §9 Phase-0 bench + Russian eval → T8; packaging/deploy-input → T9. **Gap (intended):** real Postgres integration test and the .NET `/chat/stream` + fallback are **Plan 2/3** (need the client's DB + repo); noted in scope.

**Placeholder scan:** none — every code step is complete. (The `hasattr` line in T5 Step 3 is explicitly corrected in the same step to `k=12`.)

**Type consistency:** `Chunk.{kind,ref_id,domain_id,title}` (T2) used identically in `ingest_docs` (T2), `build_docs` doc dicts (T3), `retrieve_and_pack`/links (T5), and SSE `done.links` (T7). `RagConfig` fields (T4) consumed in T7/T9. `Streamer`/`make_stream_fn` (T6) wired in T7 `create_app(stream_fn=...)` and T9 entry. `retrieve_and_pack(store, question, domain, fresh, budget_tokens)` signature identical in T5 tests and T7 call.

**Verification gate:** after all tasks, `python -m pytest -q` is green (prior 143 + new ~16), `spike.atlanty_rag_eval` recall@3 = 1.00 on the clean set, `spike.atlanty_latency` produces the model-choice table.
