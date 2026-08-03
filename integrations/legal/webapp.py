"""Legal appliance — self-contained on-prem web application.

Composes the domain-agnostic core (service.rag search index) with the legal pipeline
(integrations.legal: analyze_document, review, render_report) behind a server-rendered UI (no
external CDN — works offline in the customer's contour). One factory, model injected via stream_fn,
so it's testable with a fake and runs on any backend.

Endpoints:
  GET  /                     search-first home: query the whole archive, get cited parts (spec §4.1)
  GET  /legal/documents      upload form + document list (moved off "/" when search became the
                             front door; still reachable, linked from the search header)
  POST /legal/analyze        upload a document -> ingest, analyze, index, store -> report
  GET  /legal/seed           bulk archive intake: form + the last seed's report (ТКП §4.2)
  POST /legal/seed           index a folder of the archive for SEARCH (no model runs)
  GET  /legal/doc/{id}       stored risk report (render_report)
  POST /legal/doc/{id}/analyze  run the risk analysis of an already-seeded document, on demand
  GET  /legal/search?q=      semantic search over indexed documents (results with page citations)
  GET  /health
"""
import hashlib
import html
import os
import re as _re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from starlette.concurrency import run_in_threadpool

from service.rag import build_index, retrieve_and_pack, search_clauses
from service.review import review_document
from service.structure import clause_bodies, clause_numbers_in
from service.documents import extract, ingest_document, pages_to_docs
from service.draft import draft_from_template
from integrations.legal.auth import Auth, WRITE_ROLES
from integrations.legal.bulk import SUPPORTED, seed_folder
from integrations.legal.citation import format_citation, verified_clause
from integrations.legal.buffer import FormulationBuffer
from integrations.legal.doctypes import DOC_TYPES, classify
from integrations.legal.docx_export import build_docx, build_draft_docx
from integrations.legal.pipeline import analyze_document
from integrations.legal.report import render_report
from integrations.legal.store import LegalStore

_ASSETS = Path(__file__).parent / "assets"
_CSS = '<link rel="stylesheet" href="/assets/app.css">'


def _page(body: str) -> str:
    return (f'<!doctype html><html lang="ru"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Юридический ассистент</title>{_CSS}</head><body><div class="wrap">'
            f'<div class="top"><h1>Юридический ассистент</h1>'
            f'<div class="s">Анализ договоров и поиск по документам · на вашем сервере</div></div>'
            f'{body}</div></body></html>')


# Measured 2026-08-01, ONE GET of /legal/doc over a 300-chunk (62 KB) document, back when
# _highlight ran one `_re.sub` per distinct query word PER rendered chunk:
#     no q 0.01 s │ 200 words 0.34 │ 500 0.89 │ 512 2.36 │ 520 4.17 │ 1000 15.61 │ 2000 31.94 │
#     4000 words 64.57 s   (a slower reviewer box: 66.7 / 130.6 / 253.6 s)
# The cliff sits exactly at `re._MAXCACHE == 512`: past that many distinct patterns the module
# cache thrashes and every sub() recompiles. Uvicorn accepts a 28 KB URL (measured: 404 in 2 ms
# for an 8, 14 and 28 KB query string), the route is unauthenticated in the default configuration
# and the request is trivially parallelised — that is a hang-the-appliance primitive, not a slow
# page. `_re.escape` already protected the pattern and findall(r"\w{3,}") over a 96 KB query costs
# 3.2 ms: the regex INPUT was never the problem, the multiplication was.
#
# Two changes, both needed:
#  1. ONE alternation, compiled ONCE per request, instead of N substitutions per chunk. Same
#     fixture, after: 6 terms 6 ms │ 32 22 ms │ 64 37 ms │ 512 0.29 s │ 4000 2.14 s — linear in
#     the term count, no cliff, ~30x cheaper at the top end.
#  2. This cap, because 2.14 s of CPU bought with a 28 KB URL is still an amplifier. 64 distinct
#     terms is far past any real query (the search box's own placeholder yields 5 after the
#     3-character filter; a pasted clause runs 30–50) and costs 37 ms on the fixture above, so
#     the page stays bounded no matter how long a URL arrives. Over the cap the page SAYS so —
#     see _Highlighter.notice: a lawyer who typed 200 terms and sees 64 marked must not be left
#     to conclude that the rest simply do not occur in the document.
_HIGHLIGHT_MAX_TERMS = 64


class _Highlighter:
    """Wrap the query's words in <mark>, once per request, over many chunks.

    Matches on the ORIGINAL text and escapes each segment as it is emitted. The previous version
    escaped FIRST and substituted on the escaped string, so a query token that is exactly `amp`,
    `quot` or `x27` matched INSIDE an HTML entity — `q=amp` turned «Пункт 5 &amp; 6» into text
    rendering as the literal `&amp;amp;`, and `q=quot` mangled every quotation mark. Worse, a
    query containing `mark` re-marked the tags the function had just inserted, producing
    `</<mark>mark</mark>>`; `</<` opens an HTML5 **bogus comment**, which silently swallows
    document text up to the next `>`. No XSS was constructible (every `<` introduced is followed
    by `m` or `/`), but silent content loss in a product that sells verbatim archive wording is
    the defect. Matching the original text makes both impossible by construction: the function
    never sees, and therefore can never match, either the escaping or its own output. Every byte
    that reaches the page is still escaped — contract text is untrusted input and this is a law
    firm's browser.
    """

    __slots__ = ("_rx", "shown", "total")

    def __init__(self, query):
        seen, words = set(), []
        for w in _re.findall(r"\w{3,}", query or "", _re.UNICODE):
            low = w.lower()
            if low not in seen:
                seen.add(low)
                words.append(w)
        self.total = len(words)
        kept = words[:_HIGHLIGHT_MAX_TERMS]          # the terms the lawyer typed FIRST
        self.shown = len(kept)
        # Longest first: an alternation takes the first branch that matches at a position, so
        # listing "залог" before "залогодатель" would mark five letters of a twelve-letter word.
        kept.sort(key=len, reverse=True)
        self._rx = (_re.compile("|".join(_re.escape(w) for w in kept), _re.I | _re.UNICODE)
                    if kept else None)

    def mark(self, text):
        text = text or ""
        if self._rx is None:
            return html.escape(text)
        out, pos = [], 0
        for m in self._rx.finditer(text):
            out.append(html.escape(text[pos:m.start()]))
            out.append(f"<mark>{html.escape(m.group(0))}</mark>")
            pos = m.end()
        out.append(html.escape(text[pos:]))
        return "".join(out)

    def notice(self):
        """The disclosure that the cap applied, or "" when every term was highlighted."""
        if self.total <= self.shown:
            return ""
        return (f'<div class="muted">Выделено слов запроса: {self.shown} из {self.total} — '
                f'остальные совпадения на странице не подсвечены.</div>')


def _highlight(text, query):
    """One-shot form. The routes build ONE _Highlighter per request and reuse it across every
    chunk they render — that is the whole point of the measurement above. This exists for single
    strings and for tests."""
    return _Highlighter(query).mark(text)


def _render_hit(hit, query, hl):
    cite = html.escape(format_citation(hit["title"], hit["page"], hit["clause_nums"]))
    doc_id = hit["doc_id"] or ""
    # `doc_id` is "source#page.index" (e.g. "z1.pdf#p2.2"): html.escape() does NOT percent-encode,
    # so a naive f-string href puts a literal "#" in the URL and the browser (correctly) treats
    # everything from "#" onward as a FRAGMENT that never reaches the server -- `part` would arrive
    # truncated to "z1.pdf" and the document view could never mark the cited part `current`. quote()
    # percent-encodes each value BEFORE it goes into the URL; html.escape() then escapes the
    # resulting href for safe placement inside the `href="..."` attribute (a separate, unrelated
    # escaping step -- HTML-attribute safety, not URL safety).
    #
    # The query string alone only tells the SERVER which part to mark `current`; it does nothing
    # for the BROWSER, which only jumps/scrolls on a URL FRAGMENT (the part after the first "#").
    # /legal/doc renders each part's element with id="{ref_id}" verbatim (e.g. id="z1.pdf#p2.2"),
    # so the fragment must decode back to exactly that id. Per the HTML spec's "the indicated part
    # of the document" algorithm, an id is matched against the fragment both raw and
    # percent-decoded -- so an encoded fragment "#z1.pdf%23p2.2" resolves to id="z1.pdf#p2.2" in
    # every major engine, even though the id itself contains a literal "#". quote() percent-encodes
    # doc_id the same way it already does for `part=`, so the fragment and the query param agree.
    if doc_id:
        href = html.escape(
            f"/legal/doc?src={quote(doc_id.split('#')[0], safe='')}"
            f"&part={quote(doc_id, safe='')}&q={quote(query or '', safe='')}"
            f"#{quote(doc_id, safe='')}")
        open_btn = f'<a href="{href}"><button type="button">Открыть</button></a>'
    else:
        open_btn = '<button type="button" disabled>Открыть</button>'
    # `_render_hit`'s output is placed OUTSIDE the search `<form class="searchbar">` (see home()
    # below: the searchbar form closes right after its own submit button, before `body` -- the
    # string built from these hits -- is spliced in as a sibling). A <form> here is therefore not
    # nested inside another <form>, which browsers would otherwise silently drop.
    add_form = (f'<form method="post" action="/legal/buffer/add" style="display:inline">'
                f'<input type="hidden" name="doc_id" value="{html.escape(doc_id)}">'
                f'<button type="submit">Вставить в проект</button></form>')
    return (f'<div class="hit"><span class="cite">{cite}</span>'
            f'<div class="body">{hl.mark(hit["text"])}</div>'
            f'<div class="acts">{open_btn}<button>Скопировать</button>'
            f'{add_form}</div></div>')


# Measured 2026-08-01: 10 near-duplicate supply contracts (same template, differing only in the
# lot number and price digits -- a realistic holding archive) scored an IDENTICAL 0.5343 against a
# 10-word query. `ContextStore.retrieve_scored` sorts stably, so ties keep insertion order; a
# fixed hits[:3]/hits[3:] split then drew "Ниже — менее точные совпадения" between two hits with
# EQUAL relevance -- a drop that provably did not exist. 25% is picked to require a real, visually
# obvious cliff (a genuine cliff measured on a mixed-relevance fixture was ~98%) while still firing
# on more modest but real gaps; ties and near-ties -- the common case for near-duplicate templates
# -- fall far under it and render as one flat list instead.
RELEVANCE_GAP = 0.25


def _relevance_cut(hits):
    """Index at which to draw the "less exact matches" divider, or None for one flat list.

    Finds the single largest relative drop between consecutive (already-sorted) hits and cuts
    there ONLY if it clears RELEVANCE_GAP -- a smaller drop, including a tie, is not a cliff, just
    noise in an otherwise flat ranking and must not be presented as one. Looping i over
    1..len(hits)-1 keeps the cut index in a sane range: both the "exact" side (hits[:i]) and the
    "less exact" side (hits[i:]) always end up non-empty.
    """
    best_i, best_drop = None, 0.0
    for i in range(1, len(hits)):
        prev = hits[i - 1]["score"]
        # Guard division by zero: search_clauses already drops score<=0, but don't rely on that
        # silently holding forever -- treat a non-positive predecessor score as no drop at all.
        drop = (prev - hits[i]["score"]) / prev if prev > 0 else 0.0
        if drop > best_drop:
            best_i, best_drop = i, drop
    return best_i if best_drop >= RELEVANCE_GAP else None


# HTTP methods that cannot change state; everything else is a write and needs WRITE_ROLES.
_SAFE_METHODS = ("GET", "HEAD", "OPTIONS")

# The magnitude veto that lets hybrid retrieval say "nothing matched" (service/config.py explains
# the trade it makes: measured -10% recall on answerable club queries for +0.70 abstain precision
# on unanswerable ones). It is OFF by default in RagConfig because a chatty assistant should
# rather answer than refuse. THIS appliance is the case the config comment names as the opposite:
# ТКП §7 puts the refusal rate next to precision as a pilot criterion, and a confidently wrong
# contract term costs a lawyer more than "нет информации". So the legal default is ON — the
# operator can still retune or disable it with RAG_DENSE_ABSTAIN_FLOOR (0 = never veto).
# 0.55 is the measured optimum from bench/ru_eval.py (2026-07-30); it is calibrated on unit-norm
# cosine similarities and would need re-measuring if the embedder's score scale ever changes.
LEGAL_ABSTAIN_FLOOR = 0.55


def resolve_abstain_floor(cfg_floor):
    """The appliance's abstain floor: the operator's value if they set one, else ON at the
    measured default. Separate from RagConfig so the engine's neutral default stays neutral."""
    return LEGAL_ABSTAIN_FLOOR if cfg_floor is None else cfg_floor


def scan_folder(app: FastAPI, folder: str) -> int:
    """Startup intake of a watched folder / mounted share. Returns how many documents were INDEXED.

    Now a thin wrapper over the same bulk seed the `/legal/seed` route uses, because the previous
    implementation contradicted both the route and the ТКП on every point that matters:
      - `os.listdir` -> non-recursive: every subfolder of a real archive was invisible;
      - skip BY FILENAME -> an edited document was NEVER re-indexed, while ТКП §4.2 promises
        "переиндексирует только изменившиеся файлы". The seed compares (mtime, size);
      - a FULL model analysis (summary + extraction + risk + review) per document, at startup.
        For §7's pilot scope of "несколько сотен документов" on a CPU box that is hours before the
        appliance answers its first query. Indexing for search is cheap and is what intake owes;
        the analysis is expensive and now runs on demand (POST /legal/doc/{id}/analyze).
    Two intake paths with different re-index rules is a bug generator, so there is now one path.
    """
    if not folder or not os.path.isdir(folder):
        return 0
    return app.state.seed(folder)["ingested"]


def _login_page(error: bool = False) -> str:
    err = '<div style="color:#b23b3b;margin:8px 0;">Неверные имя пользователя или пароль</div>' if error else ""
    fld = "width:100%;padding:10px 12px;border:1px solid var(--line);border-radius:6px;margin-bottom:12px;"
    return _page(f"""
      <div class="card" style="max-width:420px;margin:60px auto;">
        <h2>Вход</h2>{err}
        <form action="/login" method="post">
          <input type="text" name="username" placeholder="Имя пользователя" autofocus required style="{fld}">
          <input type="password" name="password" placeholder="Пароль" required style="{fld}">
          <button type="submit">Войти</button>
        </form>
      </div>""")


def _draft_filename(buf: FormulationBuffer) -> str:
    """ASCII-safe, distinguishing name for a draft export.

    A hardcoded 'draft.docx' left three exports in one session indistinguishable in Downloads
    (draft.docx, draft (1).docx, draft (2).docx — the browser's own disambiguation, not ours) short
    of opening each. The item count and a short hash of the assembled text are DERIVED FROM THE
    BUFFER'S OWN CONTENTS, so they're deterministic and testable without mocking the clock: two
    exports of different buffers get a different name every time, with no timing dependency. The
    trailing timestamp additionally tells apart two exports of the SAME unchanged buffer (export,
    go do something else, export again) — that part is not asserted in tests, by design.

    ASCII-only rather than RFC 6266's `filename*=UTF-8''...`: nothing here needs to carry the
    Russian document title (that's inside the .docx, not the filename), so a bare `filename=` is
    both sufficient and safe in clients that don't parse the extended form.
    """
    n = buf.count()
    digest = hashlib.sha256(buf.assemble().encode("utf-8")).hexdigest()[:8]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"draft-{n}-{digest}-{stamp}.docx"


# The upload route's ceiling. A text-layer PDF of a 200-page contract runs ~5 MB and a DOCX
# carrying scans ~10 MB, so 25 MB takes every real document with headroom. Past it the request is
# refused instead of being read into RAM on a box whose stated design rule is never to swap;
# `await file.read()` with no argument used to materialise the whole body unbounded.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

# Copy granularity: large enough that a 25 MB upload is ~50 awaits rather than 25 000, small
# enough that one blocking write to the page cache stays sub-millisecond on the event loop.
_UPLOAD_CHUNK = 512 * 1024

# Hex characters of SHA-256 kept as a document's identity. 16 = 64 bits: a birthday collision
# needs ~4·10^9 documents, against a pilot scope of "несколько сотен".
_SOURCE_ID_CHARS = 16


def create_legal_app(stream_fn, *, store: LegalStore = None, index=None, upload_dir: str = ".",
                     embed_fns=None, budget_tokens: int = 500, preload=None,
                     users=None, password: str = None, secret: str = None,
                     intake_root: str = None, dense_weight: float = 0.7,
                     dense_abstain_floor: float = None,
                     max_upload_bytes: int = MAX_UPLOAD_BYTES,
                     count_tokens=None) -> FastAPI:
    """`intake_root`: the ONLY folder (with its subfolders) `/legal/seed` may read. The seed folder
    arrives from a form field, i.e. it is user input reaching the filesystem; unconstrained, the
    route is a read primitive that would happily index C:\\ into a search screen. None disables
    seeding rather than guessing a safe root.

    `dense_abstain_floor` is threaded into the index built here so the app has ONE construction
    site: the production entry point used to build its own index and forgot the floor, which
    silently removed the appliance's ability to refuse a query (ТКП §7).
    """
    app = FastAPI(title="Legal appliance")

    # ONE model call at a time, enforced at the factory boundary rather than per route.
    #
    # `llama_cpp.Llama` is not thread-safe: one object, one shared scratch buffer. Moving the
    # upload analysis to `run_in_threadpool` (the right fix for a 4 MB upload freezing the event
    # loop for 152 s) made concurrent entry into that object possible for the first time, and
    # nothing serialised it. Reproduced 2026-08-02 on the running appliance: two analyses fired
    # one second apart killed the process outright -- both connections dropped, exit code 139
    # (SIGSEGV). An earlier occurrence under a real user surfaced as the gentler
    # `GGML_ASSERT(src1_ptr + src1_col_stride * nrows <= params->wdata + params->wsize) failed`
    # in ggml-cpu/repack.cpp. Different symptom, same cause. On a SHARED team appliance this is
    # not an edge case: it is two lawyers working at the same time.
    #
    # Wrapped here, at the single point every route receives the model through, because the
    # alternative -- remembering a lock at each of the three call sites -- is exactly the shape
    # of guarantee this codebase has already broken once by adding a route later.
    #
    # Materialising with list() instead of `yield from` is deliberate: no route streams model
    # output to the client (checked -- there is no StreamingResponse), outputs are capped at a
    # few hundred tokens, and a generator would release the lock only when exhausted or garbage
    # collected, which is not a guarantee. This keeps the lock's lifetime exactly the call.
    #
    # This does NOT put the block back on the event loop: the caller is already in a threadpool
    # worker, so a second request waits in its own thread and /health stays responsive.
    model_lock = threading.Lock()
    _raw_stream_fn = stream_fn

    def stream_fn(system, context, question, max_tokens):      # noqa: F811 - deliberate shadow
        with model_lock:
            return list(_raw_stream_fn(system, context, question, max_tokens))

    # Exposed so the guarantee is testable from outside without driving a real 300 s inference,
    # and so a future route reaches the model through the serialised wrapper by default.
    app.state.stream_fn = stream_fn

    # users: {username:(password,role)}; a bare password maps to one 'user' (role lawyer); else open.
    _users = dict(users) if users else ({"user": (password, "lawyer")} if password else {})
    auth = Auth(_users, secret)
    st = store or LegalStore(":memory:")
    idx = index if index is not None else build_index(
        [], embed_fns=embed_fns, dense_weight=dense_weight,
        dense_abstain_floor=dense_abstain_floor)
    os.makedirs(upload_dir, exist_ok=True)
    # (mtime,size) fingerprints of what this PROCESS has indexed, and where each seeded document
    # came from. Deliberately in memory, next to the index they describe: the search index is not
    # persisted, so fingerprints that outlived it would make a restarted appliance report "0 new
    # files" over an empty search screen — a silent, total failure. A restart therefore re-reads
    # the archive (cheap: no model runs); the SQLite document list, which does persist, is not
    # duplicated because the seed only inserts sources it does not already have.
    seed_seen, seed_paths = {}, {}

    # Preload ready-made analyses (for a seeded demo / restore): each item is
    # {source, pages, result, docs?} — stored + (docs) added to the search index. No model needed.
    for item in (preload or []):
        did = st.add_document(item["source"], item.get("pages", 0))
        st.save_analysis(did, item["result"])
        if item.get("docs"):
            idx.ingest_docs(item["docs"])

    def _parse(path: str, source: str):
        """Parse once, then derive TWO views of the same document, because analysis and search want
        opposite things:
         - `docs`       verbatim page chunks -> field extraction, and `full` for the review pass.
           These must stay literal: the structure-aware view prepends an identity anchor to every
           part, so joining it would repeat the contract number once per part in the text a lawyer
           is shown.
         - `index_docs` clause-split + anchored -> the search index only. Measured on multi-clause
           RU contracts: the answering clause reaches the prompt 0.375 -> 0.812 of the time at the
           same token cost (service/structure.py). No-op for unstructured or short documents.

        The index view is stamped with the document's recognised TYPE. Without it `pages_to_docs`
        defaults `kind="doc"`, which matches none of the thirteen DOC_TYPES keys: every document
        uploaded through this route was invisible to every type filter on the search screen, while
        the filter tests passed because their fixtures hand-wrote `kind` into a hand-built index.
        `classify` is deterministic and rule-based (no model call), so typing costs nothing here
        and stays identical to the type a bulk seed of the same file would assign.
        """
        pages = extract(path)
        docs = pages_to_docs(pages, source=source)
        full = "\n".join(d.get("text", "") for d in docs)
        kind = classify(os.path.splitext(os.path.basename(source))[0], full)
        index_docs = pages_to_docs(pages, source=source, kind=kind, structure_aware=True)
        return docs, index_docs, full

    def _analyze(docs, full):
        # `count_tokens` is what lets the summary say it was cut off. Without it the analysis
        # cannot tell "the model finished" from "the model ran out of budget", so it reports
        # nothing rather than guessing -- and the page then shows a sentence ending mid-word as
        # though it were the whole document.
        res = analyze_document(docs, stream_fn, count_tokens=count_tokens)
        res["review"] = review_document(stream_fn, full)
        # Review issues carry clause references exactly as risk flags do, and go through the same
        # renderer, so they need the same verification against the document -- otherwise half the
        # page vouches for its citations and the other half does not.
        bodies = clause_bodies(full)
        res["review"]["issue_clauses"] = {i: verified_clause(i, bodies)
                                          for i in (res["review"].get("issues") or [])}
        return res

    # One writer at a time into the store and the index. The analysis now runs in a THREADPOOL
    # (see the `analyze` route), so two uploads really can arrive here together, and
    # ContextStore.ingest_docs rebuilds the whole retriever on each call.
    ingest_lock = threading.Lock()

    # ------------------------------------------------------------------ background analysis queue
    #
    # Seeding indexes for SEARCH in seconds; the risk analysis is minutes. Measured on the dev box
    # with the 7B: 215, 286, 303 and 379 s per document. They cannot overlap -- `model_lock` above
    # exists because two concurrent inferences segfaulted the process -- so the honest shape is a
    # queue of one worker, not a fan-out.
    #
    # That arithmetic is why the seed does not analyse inline: 15 documents is ~1.2 h and the §7
    # pilot's "несколько сотен" is over a day. Blocking the appliance for that is what the previous
    # startup scan did. So: index immediately, analyse in the background, and let the lawyer see
    # exactly where the queue is instead of a spinner with no end in sight.
    #
    # A document someone OPENS jumps to the head. It cannot preempt -- an inference in flight
    # cannot be interrupted -- so the worst case is one document's wait, which the UI states.
    _q = []                                   # doc_ids waiting, head first
    _q_lock = threading.Lock()
    _q_state = {"current": None, "done": 0, "failed": 0, "durations": [], "worker": None,
                # Documents the queue gave up on, so they are never re-queued. Without this, a
                # document whose source file has gone would be re-added by every page view: the
                # waiting page reloads on "abandoned", the route re-queues on open, and the pair
                # becomes a retry loop that burns the CPU the queue is trying to ration.
                "failed_ids": set()}

    def _eta_seconds():
        """Rough remaining time. Uses THIS box's measured durations once there are any; the seed
        default is the observed average rather than an invented round number."""
        d = _q_state["durations"]
        per = (sum(d) / len(d)) if d else 300.0
        with _q_lock:
            pending = len(_q) + (1 if _q_state["current"] is not None else 0)
        return int(per * pending)

    def _analyse_one(doc_id: int) -> bool:
        """The same work `/legal/doc/{id}/analyze` does. Shared so the queue and the button cannot
        drift apart -- two paths to one operation is how one of them quietly stops matching."""
        row = next((d for d in st.list_documents() if d["id"] == doc_id), None)
        path = seed_paths.get(row["source"]) if row else None
        if path is None or not os.path.isfile(path):
            return False
        docs, _, full = _parse(path, row["source"])
        st.save_analysis(doc_id, _analyze(docs, full))
        return True

    def _drain():
        """Process the queue until it is empty, then exit. No idle thread at rest: the app is
        created hundreds of times across the test suite, and a parked worker per app would leak
        threads for the whole run."""
        while True:
            with _q_lock:
                if not _q:
                    _q_state["current"] = None
                    _q_state["worker"] = None
                    return
                doc_id = _q.pop(0)
                _q_state["current"] = doc_id
            started = time.perf_counter()
            try:
                ok = _analyse_one(doc_id)
                took = time.perf_counter() - started
                if ok:
                    _q_state["done"] += 1
                    _q_state["durations"].append(took)
                    del _q_state["durations"][:-20]      # recent history only
                    st.log("analyze", f"doc {doc_id} (очередь, {took:.0f} с)")
                else:
                    _q_state["failed"] += 1
                    _q_state["failed_ids"].add(doc_id)
                    st.log("analyze_failed", f"doc {doc_id}: исходный файл недоступен")
            except Exception as ex:                       # one bad document must not stop the rest
                _q_state["failed"] += 1
                _q_state["failed_ids"].add(doc_id)
                st.log("analyze_failed", f"doc {doc_id}: {type(ex).__name__}: {ex}")

    def _ensure_worker():
        w = _q_state["worker"]
        if w is None or not w.is_alive():
            w = threading.Thread(target=_drain, name="legal-analysis", daemon=True)
            _q_state["worker"] = w
            w.start()

    def enqueue_analysis(doc_ids, front=False):
        """Queue documents that have no analysis yet. `front=True` for a document a human is
        looking at. Returns how many were actually added."""
        added = 0
        with _q_lock:
            for doc_id in doc_ids:
                if doc_id in _q or doc_id == _q_state["current"]:
                    if front and doc_id in _q:
                        _q.remove(doc_id)
                        _q.insert(0, doc_id)
                    continue
                if st.get_analysis(doc_id) is not None or doc_id in _q_state["failed_ids"]:
                    continue
                _q.insert(0, doc_id) if front else _q.append(doc_id)
                added += 1
        if added:
            _ensure_worker()
        return added

    app.state.enqueue_analysis = enqueue_analysis

    def _human_eta(secs):
        if secs < 90:
            return "меньше минуты"
        if secs < 3600:
            return f"около {round(secs / 60)} мин"
        return f"около {secs / 3600:.1f} ч".replace(".0 ч", " ч")

    def _queue_sentence(s):
        """One line a human can act on. A ring that spins with no numbers is worse than none:
        on a queue measured in hours the reader cannot tell progress from a hang."""
        if not s["running"]:
            return "Очередь пуста." if s["done"] else "Анализ ещё не запускался."
        pos = s["done"] + s["failed"] + 1
        line = f"Анализ: документ {pos} из {s['total']} · осталось {_human_eta(s['eta_seconds'])}"
        return line + (f" · не удалось: {s['failed']}" if s["failed"] else "")

    def _queue_status(doc_id=None):
        with _q_lock:
            pending, current = len(_q), _q_state["current"]
        done, failed = _q_state["done"], _q_state["failed"]
        total = done + failed + pending + (1 if current is not None else 0)
        s = {"pending": pending, "current": current, "done": done, "failed": failed,
             "total": total, "eta_seconds": _eta_seconds(),
             "running": current is not None or pending > 0}
        s["sentence"] = _queue_sentence(s)
        if doc_id is not None:
            # The waiting page asks about ONE document. `ready` also turns True when the queue
            # gave up on it, so a file whose source vanished cannot leave the reader waiting for
            # something that will never arrive -- the reloaded page then shows the real state.
            with _q_lock:
                queued = doc_id in _q or doc_id == _q_state["current"]
            s["ready"] = st.get_analysis(doc_id) is not None
            s["failed_here"] = doc_id in _q_state["failed_ids"]
            s["abandoned"] = (not s["ready"]) and (not queued)
        return s

    def analyze_and_store(path: str, source: str = None):
        """Parse → analyze → store → index one document. Every step is blocking and CPU-bound, so
        this must NOT be called on the event loop; the upload route hands it to the threadpool.

        `source` is the document's IDENTITY (the `analyze` route explains the scheme). It defaults
        to the basename for callers that have nothing better, but the upload route always passes
        the content-addressed path, because a bare basename made two different contracts named
        "Договор поставки.pdf" one document.
        """
        source = source or os.path.basename(path)
        try:
            docs, index_docs, full = _parse(path, source)
        except Exception as ex:
            # A supported extension whose BYTES are not that format: a renamed file, a truncated
            # transfer, an image-only scan. That is a bad request, not an appliance fault, and it
            # must reach the lawyer as a sentence rather than as a traceback and an HTTP 500.
            raise HTTPException(
                status_code=400,
                detail=f"не удалось прочитать документ: {type(ex).__name__}") from ex
        # INDEX now, ANALYSE later. The analysis is 215-379 s on this hardware (measured) and
        # cannot overlap with another, so doing it inline made an upload hold its HTTP response
        # for minutes -- the same mistake the old blocking startup scan made, one document at a
        # time. The document is searchable the moment this returns; the queue fills in the risk
        # report and the document page shows where it is.
        with ingest_lock:
            doc_id = next((d["id"] for d in st.list_documents() if d["source"] == source), None)
            if doc_id is None:
                doc_id = st.add_document(source, len(docs))
            else:
                # Same identity means the same bytes, so the same parts. Drop the superseded ones
                # instead of indexing this document twice — the seed path does exactly this for a
                # file that changed (ContextStore has no remove; the engine change is in the
                # report).
                idx.chunks[:] = [c for c in idx.chunks
                                 if (c.ref_id or "").split("#")[0] != source]
            st.log("upload_indexed", f"{source} -> doc {doc_id}")
            idx.ingest_docs(index_docs)                        # add to the search index
        # Front of the queue: someone just uploaded this and is looking at it.
        enqueue_analysis([doc_id], front=True)
        return doc_id

    def _intake_target(folder: str) -> str:
        """The absolute folder a seed may read, or an HTTPException saying why not.

        `folder` is a form field. Constrained to `intake_root` and its subfolders (a subfolder is
        allowed because re-seeding one year's directory is the normal operation on an archive that
        is filled by hand). realpath() before comparing, so a symlink or `..` inside the root
        cannot walk out of it; containment is checked BEFORE existence, so probing for paths
        outside the root cannot be distinguished from an ordinary refusal.
        """
        if not intake_root:
            raise HTTPException(status_code=400,
                                detail="загрузка архива не настроена: задайте LEGAL_INTAKE_DIR")
        root = os.path.realpath(intake_root)
        target = os.path.realpath(folder.strip() or root)
        if target != root and not target.startswith(root + os.sep):
            raise HTTPException(status_code=403,
                                detail="папка вне разрешённого каталога архива")
        if not os.path.isdir(target):
            raise HTTPException(status_code=404, detail="папка не найдена")
        return target

    # Documents handed to ingest_docs per index rebuild. ContextStore.ingest_docs re-indexes the
    # whole retriever on every call, so one call per file makes a several-hundred-document seed
    # quadratic; one call for the whole archive would stage the ~47 KB/document bulk.py exists to
    # avoid. Batching keeps both bounded (100 documents ~ 5 MB in flight).
    _SEED_BATCH = 100

    def seed_archive(folder: str) -> dict:
        """Index a folder of the archive for SEARCH. No model runs — see scan_folder's docstring.

        Returns bulk.seed_folder's report (ingested / failed / empty) plus the folder and elapsed
        time, so the page can name every file the operator did NOT get.
        """
        started = datetime.now()
        # Identities are relative to the ARCHIVE root, never to the folder being scanned, so
        # seeding one subfolder produces the same `source` (and therefore the same document row,
        # ref_ids and fingerprints) as the full seed that covered it.
        rel_root = os.path.realpath(intake_root) if intake_root else os.path.realpath(folder)
        seen = seed_seen.setdefault(rel_root, {})
        known_sources = {d["source"] for d in st.list_documents()}      # rows in SQLite (persists)
        # Sources whose parts are in the search INDEX (does not persist). The two sets differ on
        # exactly the case that matters after a restart: every document is a known row, and none
        # is indexed. Testing the wrong one there would force a prune + index rebuild per file and
        # turn the boot seed quadratic.
        indexed_sources = {(c.ref_id or "").split("#")[0]
                           for c in getattr(idx, "chunks", []) if c.ref_id}
        pending = []

        def flush():
            if pending:
                idx.ingest_docs([d for doc in pending for d in doc["docs"]])
                pending.clear()

        def on_document(doc):
            src = doc["source"]
            if src in indexed_sources:
                # A CHANGED file that is already indexed. Its superseded parts must go before the
                # new ones arrive, or the search screen would offer both wordings of the same
                # clause as current — the confident-wrong-term failure ТКП §7 measures. Filtering
                # the store's own chunk list is app-side surgery; ContextStore has no remove (the
                # engine change this wants is named in the report).
                flush()
                idx.chunks[:] = [c for c in idx.chunks
                                 if (c.ref_id or "").split("#")[0] != src]
            if src not in known_sources:
                st.add_document(src, doc["pages"])
                known_sources.add(src)
            indexed_sources.add(src)
            seed_paths[src] = doc["path"]
            pending.append(doc)
            if len(pending) >= _SEED_BATCH:
                flush()
            # Recorded only for a document that really reached the index: a fingerprint written
            # for a file that failed or extracted to nothing would skip it forever after.
            seen[doc["rel"]] = doc["fingerprint"]

        def on_progress(done, total, name):
            app.state.seed_progress = {"done": done, "total": total, "name": name}

        result = seed_folder(folder, known=seen, on_progress=on_progress,
                             on_document=on_document, rel_root=rel_root)
        flush()
        result = {k: result[k] for k in ("ingested", "failed", "empty")}
        result["folder"] = folder
        result["secs"] = round((datetime.now() - started).total_seconds(), 1)
        st.log("seed", f"{folder}: {result['ingested']} indexed, "
                       f"{len(result['failed'])} failed, {len(result['empty'])} empty")
        # Everything that arrived without an analysis goes into the background queue. Search is
        # already live at this point; the queue only fills in the risk reports, one at a time.
        result["queued"] = enqueue_analysis(
            [d["id"] for d in st.list_documents() if st.get_analysis(d["id"]) is None])
        app.state.last_seed = result
        return result

    @app.middleware("http")
    async def guard(request, call_next):
        # session gate (only when users are configured); /login, /logout, /health stay open.
        if auth.enabled and request.url.path not in ("/login", "/logout", "/health"):
            cl = auth.claims(request.cookies.get(Auth.COOKIE))
            if not cl:
                return RedirectResponse("/login", status_code=303)
            # Gate on the METHOD, not on a list of paths. The list was ("/legal/analyze",
            # "/legal/draft") and three mutating buffer routes added later were never added to it,
            # so a documented read-only `viewer` could add to, remove from and WIPE the shared team
            # draft. A path list has to be remembered on every new route; "a POST changes something"
            # is true by construction. A prefix match (/legal/buffer/) would have caught those three
            # and also closed GET /legal/buffer/export, which is a read.
            if request.method not in _SAFE_METHODS and cl["role"] not in WRITE_ROLES:
                return HTMLResponse(_page('<div class="card">Недостаточно прав: у роли «просмотр» '
                                          'нет доступа к изменению данных — загрузке документов и '
                                          'архива, составлению черновика и правке проекта '
                                          'документа. <a href="/">Назад</a></div>'),
                                    status_code=403)
        return await call_next(request)

    @app.get("/login", response_class=HTMLResponse)
    def login_get():
        return _login_page()

    @app.post("/login")
    def login_post(username: str = Form(""), password: str = Form("")):
        role = auth.check(username, password) if auth.enabled else "lawyer"
        if role:
            resp = RedirectResponse("/", status_code=303)
            resp.set_cookie(Auth.COOKIE, auth.issue(username or "user", role),
                            httponly=True, samesite="lax", max_age=auth.ttl)
            st.log("login", f"{username} ok ({role})")
            return resp
        st.log("login", f"{username} fail")
        return HTMLResponse(_login_page(error=True), status_code=401)

    @app.get("/logout")
    def logout():
        resp = RedirectResponse("/login", status_code=303)
        resp.delete_cookie(Auth.COOKIE)
        return resp

    @app.get("/health")
    def health():
        return {"status": "ok", "documents": len(st.list_documents()), "chunks": len(idx)}

    @app.get("/assets/{name}")
    def asset(name: str):
        # Served from disk rather than a CDN: the appliance runs air-gapped, and an outbound
        # request from the customer's contour is incompatible with attorney-client privilege.
        try:
            path = (_ASSETS / name).resolve()
            ok = _ASSETS.resolve() in path.parents and path.is_file()
        except (ValueError, OSError):
            # A NUL byte makes Path.resolve() raise ValueError("embedded null character"), and
            # some invalid Windows names raise OSError from the stat. Measured 2026-08-01 against
            # real uvicorn: /assets/app.css%00.png and /assets/app%00.css were an HTTP 500 plus a
            # traceback in the appliance's log, while every sibling bad name — a missing file, an
            # encoded backslash, `..`, an absolute path, a 300-char name — returned a quiet 404.
            # One malformed name should not look different from any other malformed name.
            ok = False
        if not ok:
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(path, media_type="text/css" if name.endswith(".css") else None)

    @app.get("/legal/documents", response_class=HTMLResponse)
    def documents_page():
        # Moved off "/" when search became the front door (spec §4.1) — the upload path and the
        # document list stay fully reachable, just no longer the first thing a lawyer sees.
        def _action(d):
            if d["analyzed"]:
                return f'<a href="/legal/doc/{d["id"]}">отчёт</a>'
            if d["source"] in seed_paths:
                # Seeded documents are indexed for search but deliberately not analyzed; this is
                # the "opened for analysis" affordance that makes that promise real.
                return (f'<form method="post" action="/legal/doc/{d["id"]}/analyze" '
                        f'style="display:inline"><button type="submit">Анализ рисков</button>'
                        f'</form>')
            return ""

        rows = "".join(
            f'<tr><td>{d["id"]}</td><td>{html.escape(d["source"])}</td><td>{d["pages"] or "—"}</td>'
            f'<td>{"✔" if d["analyzed"] else "—"}</td>'
            f'<td>{_action(d)}</td></tr>'
            for d in st.list_documents()) or '<tr><td colspan=5 class="muted">пока нет документов</td></tr>'
        body = f"""
        <div class="card muted"><a href="/">← Поиск по архиву</a></div>
        <div class="card"><h2>Загрузить договор на анализ</h2>
          <form action="/legal/analyze" method="post" enctype="multipart/form-data">
            <input type="file" name="file" accept=".pdf,.docx,.txt" required>
            <button type="submit">Проанализировать</button>
          </form>
          <div class="muted" style="margin-top:8px;">PDF / Word / текст. Обработка локально; данные не покидают контур.</div>
          <div class="muted" style="margin-top:8px;"><a href="/legal/seed">Загрузить архив из папки →</a> (весь каталог за один проход, без анализа)</div>
        </div>
        <div class="card"><h2>Поиск по документам</h2>
          <form action="/legal/search" method="get">
            <input type="text" name="q" placeholder="например: где условие о неустойке свыше 1%?">
            <button type="submit">Искать</button>
          </form>
          <div class="muted" style="margin-top:8px;"><a href="/legal/draft">Составить документ →</a> (черновик по шаблону)</div>
        </div>
        <div class="card"><h2>Документы</h2>
          <table><tr><th>#</th><th>Документ</th><th>Стр.</th><th>Анализ</th><th></th></tr>{rows}</table>
        </div>"""
        return _page(body)

    @app.get("/legal/seed", response_class=HTMLResponse)
    def seed_page():
        """Bulk archive intake (ТКП §4.2). The form plus the LAST seed's report — the per-file
        failure list is the point of the page: an archive load that quietly indexed 480 of 500
        documents looks identical to a successful one until a lawyer's search comes back empty."""
        if not intake_root:
            form = ('<div class="muted">Загрузка архива не настроена. Задайте переменную '
                    '<code>LEGAL_INTAKE_DIR</code> (в compose — том <code>/intake</code>) и '
                    'перезапустите приложение: путь к папке приходит из формы, поэтому читать '
                    'разрешено только внутри этого каталога.</div>')
        else:
            root = html.escape(str(intake_root))
            form = (f'<form action="/legal/seed" method="post">'
                    f'<input type="text" name="folder" value="{root}">'
                    f'<button type="submit">Загрузить архив</button></form>'
                    f'<div class="muted" style="margin-top:8px;">Разрешён каталог '
                    f'<code>{root}</code> и его подпапки, включая вложенные. Повторный запуск '
                    f'перечитывает только изменившиеся файлы (сравнение по дате и размеру).</div>')

        last = getattr(app.state, "last_seed", None)
        if last is None:
            report = '<div class="muted">Загрузка ещё не выполнялась.</div>'
        else:
            def _lines(items, fmt):
                return "".join(f"<li>{fmt(i)}</li>" for i in items)

            failed = last["failed"]
            empty = last["empty"]
            report = (
                f'<div>Проиндексировано документов: <b>{last["ingested"]}</b> '
                f'за {last["secs"]} с · папка <code>{html.escape(str(last["folder"]))}</code></div>')
            if failed:
                report += (f'<div class="failures"><b>Не удалось прочитать '
                           f'({len(failed)}):</b><ul>'
                           + _lines(failed, lambda f: f'{html.escape(f["name"])} — '
                                                      f'{html.escape(f["error"])}')
                           + '</ul></div>')
            if empty:
                report += (f'<div class="failures"><b>Без извлекаемого текста '
                           f'({len(empty)}):</b><ul>'
                           + _lines(empty, lambda e: f'{html.escape(e["name"])} — '
                                                     f'{html.escape(e["reason"])}')
                           + '</ul></div>')
            if not failed and not empty:
                report += '<div class="muted">Ошибок нет.</div>'
        return _page(f"""
        <div class="card muted"><a href="/">← Поиск по архиву</a> ·
          <a href="/legal/documents">Документы</a></div>
        <div class="card"><h2>Загрузка архива из папки</h2>{form}
          <div class="muted" style="margin-top:12px;">Загруженные документы сразу доступны
            в <b>поиске</b> с указанием документа, страницы и пунктов, и им проставляется
            распознанный вид документа. <b>Анализ рисков при загрузке не выполняется</b> — он
            занимает минуты на документ и запускается по требованию, когда документ открывают
            для анализа (кнопка «Анализ рисков» в списке документов).</div>
        </div>
        <div class="card"><h2>Результат последней загрузки</h2>{report}</div>""")

    @app.post("/legal/seed")
    def seed_do(folder: str = Form("")):
        seed_archive(_intake_target(folder))
        return RedirectResponse("/legal/seed", status_code=303)

    @app.get("/", response_class=HTMLResponse)
    def home(q: str = "", kind: list[str] = Query(default=[])):
        store = app.state.index
        total = len(getattr(store, "chunks", []))
        # kinds=() means "no filter" to search_clauses (an empty set never narrows), which is
        # exactly "user checked nothing" -> unfiltered search. FastAPI repeats `kind` once per
        # checked box, so a multi-select is a UNION of kinds, not an intersection.
        kinds = tuple(kind)
        hits = search_clauses(store, q, k=10, kinds=kinds) if q and total else []
        # ONE compiled alternation for the whole page, not one _re.sub per query word per hit.
        hl = _Highlighter(q)
        if not total:
            # The call to action has to lead somewhere: this screen advertised a drag-and-drop
            # that did not exist, while the bulk seeder it describes had no route at all.
            body = ('<div class="empty"><h2>Архив пуст</h2>'
                    '<div class="drop"><a href="/legal/seed">Загрузить папку с архивом '
                    'документов →</a><br>'
                    '<span class="muted">поиск заработает после индексации; анализ рисков '
                    'запускается отдельно, по документу</span></div></div>')
        elif q and not hits:
            if kind:
                # A filter that silently returns nothing looks identical to "the archive has
                # nothing" unless the page says the filter may be the cause and offers a way
                # back to the same query with no filters.
                back = html.escape(f"/?q={quote(q)}")
                body = (f'<div class="empty"><h2>Ничего не найдено</h2>'
                        f'<div class="muted">Возможно, дело в выбранных фильтрах по типу '
                        f'документа. <a href="{back}">Искать без фильтров →</a></div></div>')
            else:
                body = ('<div class="empty"><h2>Ничего не найдено</h2>'
                        '<div class="muted">Уточните запрос или снимите фильтры.</div></div>')
        else:
            cut = _relevance_cut(hits)
            if cut is None:
                body = "".join(_render_hit(h, q, hl) for h in hits)
            else:
                exact = "".join(_render_hit(h, q, hl) for h in hits[:cut])
                rest = "".join(_render_hit(h, q, hl) for h in hits[cut:])
                body = exact + '<div class="sep">Ниже — менее точные совпадения</div>' + rest
        filters = "".join(
            f'<label><input type="checkbox" name="kind" value="{k}"'
            f'{" checked" if k in kind else ""}> {html.escape(v)}</label><br>'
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
              <div class="muted">Поиск по {total} фрагментам архива · со ссылкой на документ и страницу
                · <a href="/legal/documents">Загрузить / документы →</a>
                · <a href="/legal/buffer">Проект документа ({app.state.buffer.count()})</a></div>
              {hl.notice()}
              <div style="margin-top:16px;">{body}</div>
              <div class="muted" style="margin-top:24px;">
                Результаты — кандидаты для проверки юристом. Формулировки приведены дословно из архива.</div>
            </div>
            <div class="col related"><h3>Похожие документы</h3><div class="muted">—</div></div>
          </div>''')

    def _unlink(path):
        """Remove a file. Never raises: this runs on failure paths, where a second exception
        would replace the real one."""
        try:
            os.remove(path)
        except OSError:
            pass

    def _discard_stored(path):
        """Remove a stored document and the identity directory it was alone in.

        Explicitly NOT upload_dir itself: `os.path.dirname` of a staged file is upload_dir, and
        rmdir-ing that the first time an upload failed into an otherwise empty volume would delete
        the appliance's only writable directory.
        """
        _unlink(path)
        parent = os.path.dirname(path)
        if os.path.abspath(parent) != os.path.abspath(upload_dir):
            try:
                os.rmdir(parent)                    # only succeeds while it is empty
            except OSError:
                pass

    def _too_large(limit):
        shown = f"{limit // (1024 * 1024)} МБ" if limit >= 1024 * 1024 else f"{limit // 1024} КБ"
        return HTTPException(status_code=413, detail=f"файл больше допустимых {shown}")

    @app.post("/legal/analyze")
    async def analyze(file: UploadFile = File(...)):
        """Upload one document: validate → store under a content address → analyze → index.

        IDENTITY (the reason this route is not three lines). `ref_id` is "source#page.index", and
        `source` used to be `os.path.basename(file.filename)`. Two genuinely different contracts
        both named "Договор поставки.pdf" — a 2024/ and a 2025/ folder, or simply two lawyers
        uploading — therefore shared every ref_id. Measured 2026-08-01: searching МАЗУТА rendered
        the МАЗУТА clause, and «Вставить в проект» put the OTHER contract's ЦЕМЕНТА clause into
        the shared draft under the citation "Договор поставки.txt · стр. 1 · п. 1–2"; the exported
        DOCX then carried a verbatim quotation attributed to a document it did not come from.
        `/legal/doc?src=` rendered both contracts merged into one, and the second upload silently
        overwrote the first on disk. For an appliance whose one promise is "this wording, from
        that document", that is the product failing — quietly, and in the direction that leaks one
        client's confidential wording into another's paperwork.

        `source` is now "<sha256[:16]>/<basename>": the path of the STORED file relative to
        `upload_dir`. That is the same convention bulk.py already chose for a seeded file relative
        to the archive root, so the two intake paths produce one kind of identity rather than two.
        `pages_to_docs` still derives the human `title` with basename(), so the citation a lawyer
        checks still reads "Договор поставки.pdf" and never shows a hash.

        A CONTENT hash rather than a per-upload counter or a timestamp, deliberately: it is the
        only one of the three that ALSO makes re-uploading the same file a no-op. Two lawyers
        sending the same PDF, or one double-clicking, must converge on one document — a counter
        would hand them two identities, two on-disk copies and every clause indexed twice. It
        needs no persisted state, survives a restart, is stable across machines, and is safe when
        two uploads race, none of which is true of a counter.

        BLOCKING WORK. This handler is `async def`, so anything blocking it does runs on the event
        loop and stalls every other request. Measured against real uvicorn with the analysis
        inline: /health baseline 1.7–2.4 ms, but 2.6 s during a 1 MB .txt upload, 6.3 s at 2 MB
        and 15.5 s at 4 MB (a slower reviewer box: 14.1 / 73 / 152 s) — every other lawyer queued,
        and the Docker HEALTHCHECK (5 s timeout, 3 retries) flapped on an ordinary upload. The
        analysis therefore goes to the threadpool, and the body is copied in bounded chunks
        instead of `await file.read()` materialising it whole in RAM.
        """
        name = os.path.basename(file.filename or "document")
        # os.path.basename collapses BOTH separators on this deployment (ntpath) and "/" on POSIX,
        # so "../../x", "..\\..\\x" and "/etc/x" all reduce to "x". Verified, and deliberately not
        # guarded a second time: a redundant check invites the reader to assume the first is
        # unsound. tests/test_upload_identity.py asserts it rather than trusting it.
        ext = os.path.splitext(name)[1].lower()
        if ext not in SUPPORTED:
            # BEFORE a single byte is written. The body used to land in upload_dir/<basename> and
            # only then meet extract()'s extension check: payload.exe, notes.zip and an
            # extension-less `noext` all reached the appliance's only writable volume and STAYED
            # there after the route 500'd — unbounded, uncleaned, attacker-named writes.
            raise HTTPException(
                status_code=415,
                detail=f"неподдерживаемый тип файла: {ext or '(без расширения)'}. "
                       f"Допустимы: {', '.join(SUPPORTED)}")
        # Starlette has already parsed the multipart body by the time a handler runs (into RAM up
        # to its spool size, then into a temp file), so this bounds what the APPLIANCE copies,
        # hashes, keeps and analyses — not what the ASGI server buffered. A hard pre-parse ceiling
        # belongs in front of uvicorn; `file.size` is checked first anyway so an oversized body is
        # refused without being copied a second time.
        limit = max_upload_bytes
        if (file.size or 0) > limit:
            raise _too_large(limit)

        digest = hashlib.sha256()
        staging = os.path.join(upload_dir, f".incoming-{uuid.uuid4().hex}{ext}")
        try:
            written = 0
            with open(staging, "wb") as fh:
                while True:
                    # Chunked, not `await file.read()`: the unbounded form materialised the whole
                    # body in RAM. The counter is the authoritative check — a chunked-transfer
                    # request carries no Content-Length for `file.size` to have come from.
                    part = await file.read(_UPLOAD_CHUNK)
                    if not part:
                        break
                    written += len(part)
                    if written > limit:
                        raise _too_large(limit)
                    digest.update(part)
                    fh.write(part)
            source = f"{digest.hexdigest()[:_SOURCE_ID_CHARS]}/{name}"
            dest = os.path.join(upload_dir, *source.split("/"))
            # Identical bytes under an identity we already analysed: nothing to do but show it.
            seen = next((d for d in st.list_documents()
                         if d["source"] == source and d["analyzed"]), None)
            if seen is not None:
                st.log("upload", f"{source} — уже в архиве, документ {seen['id']}")
                return RedirectResponse(f"/legal/doc/{seen['id']}", status_code=303)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            fresh = not os.path.exists(dest)
            os.replace(staging, dest)          # atomic, and never over an unrelated document
            # The background queue re-reads the file when it gets to this document, and it looks
            # the path up here. Registering ONLY on the seed path left every uploaded document
            # unanalysable: the worker found no source and marked it permanently failed.
            seed_paths[source] = dest
        finally:
            _unlink(staging)                   # a no-op once os.replace has moved it
        st.log("upload", source)
        try:
            doc_id = await run_in_threadpool(analyze_and_store, dest, source)
        except BaseException:
            # No debris: the body earned its place in the archive only by becoming a document.
            # `fresh` guards the case where these bytes were already stored by an earlier upload.
            if fresh:
                _discard_stored(dest)
            st.log("upload_failed", source)
            raise
        return RedirectResponse(f"/legal/doc/{doc_id}", status_code=303)

    @app.get("/legal/analysis/status")
    def analysis_status(doc: int = None):
        """Where the background queue is. Polled by the waiting page; also the honest answer to
        'is this thing doing anything', which a bare spinner cannot give. `?doc=` additionally
        reports whether THAT document is ready, or was abandoned."""
        return _queue_status(doc)

    @app.get("/legal/doc/{doc_id}", response_class=HTMLResponse)
    def doc(doc_id: int):
        res = st.get_analysis(doc_id)
        if res is not None:
            return HTMLResponse(render_report(res, docx_url=f"/legal/doc/{doc_id}/docx"))

        row = next((d for d in st.list_documents() if d["id"] == doc_id), None)
        if row is None:
            return HTMLResponse(_page('<div class="card">Документ не найден. '
                                      '<a href="/">На главную</a></div>'), status_code=404)

        # Indexed but not yet analysed. Opening it is the strongest signal we have about what
        # matters right now, so it goes to the HEAD of the queue. It cannot preempt an inference
        # already running, so the page says the wait is at most one document rather than implying
        # it is next this second.
        source = html.escape(str(row["source"]))
        if doc_id in _q_state["failed_ids"]:
            return HTMLResponse(_page(
                f'<div class="card"><h2>Анализ не выполнен</h2>'
                f'<div class="muted" style="margin-bottom:12px;">{source}</div>'
                f'<div>Исходный файл документа недоступен, поэтому отчёт о рисках построить '
                f'не удалось. Документ остаётся доступным в поиске. Проверьте, что файл на месте '
                f'в папке архива, и запустите загрузку архива заново.</div>'
                f'<div style="margin-top:16px;"><a href="/legal/documents">← К списку '
                f'документов</a></div></div>'), status_code=200)
        enqueue_analysis([doc_id], front=True)
        return HTMLResponse(_waiting_page(doc_id, source))

    def _waiting_page(doc_id, source):
        st_now = _queue_status()
        return _page(f'''
          <div class="card" id="wait">
            <h2>Анализ рисков готовится</h2>
            <div class="muted" style="margin-bottom:14px;">{source}</div>
            <div class="ring" role="status" aria-live="polite"></div>
            <div id="qtext" style="margin-top:14px;">{_queue_sentence(st_now)}</div>
            <div class="muted" style="margin-top:14px;max-width:620px;">
              Документ уже <b>доступен в поиске</b> — ждать нужно только отчёт о рисках.
              Анализ занимает несколько минут на документ и выполняется по одному:
              одновременный запуск двух анализов недопустим для этой модели.
              Открытый документ переставлен в начало очереди, но прервать уже идущий анализ нельзя,
              поэтому ожидание — не более одного документа сверх текущего.
            </div>
            <div style="margin-top:16px;"><a href="/legal/documents">← К списку документов</a></div>
          </div>
          <script>
          // Inline on purpose: the appliance is air-gapped and must issue no outbound request.
          // Polls the queue and swaps one line of text; reloads only when THIS document is ready,
          // so the page does not blink and the reader does not lose their place.
          (function () {{
            function tick() {{
              fetch('/legal/analysis/status?doc={int(doc_id)}', {{credentials: 'same-origin'}})
                .then(function (r) {{ return r.json(); }})
                .then(function (s) {{
                  var el = document.getElementById('qtext');
                  if (el) {{ el.textContent = s.sentence || ''; }}
                  // Reload on `abandoned` too: a document the queue gave up on must show its real
                  // state instead of spinning for something that will never arrive.
                  if (s.ready || s.abandoned) {{ location.reload(); }}
                }})
                .catch(function () {{ /* a failed poll must not break the page */ }});
            }}
            setInterval(tick, 4000);
          }})();
          </script>''')

    @app.post("/legal/doc/{doc_id}/analyze")
    def analyze_seeded(doc_id: int):
        """Run the risk analysis of an already-seeded document, on demand.

        The seed indexes for search and stops there, because summary + extraction + risk + review
        is minutes per document on a CPU box; multiplied by the §7 pilot's several hundred
        documents it is the difference between an appliance that answers today and one that
        answers tomorrow. The analysis writes onto the EXISTING document row and does not touch
        the index: the seed already put this document's parts there, with the same clause split
        and the same recognised type, so re-ingesting would duplicate every part.
        """
        row = next((d for d in st.list_documents() if d["id"] == doc_id), None)
        path = seed_paths.get(row["source"]) if row else None
        if path is None or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="исходный файл документа недоступен")
        docs, _, full = _parse(path, row["source"])
        res = _analyze(docs, full)
        st.save_analysis(doc_id, res)
        st.log("analyze", f"{row['source']} -> doc {doc_id} (по требованию)")
        return RedirectResponse(f"/legal/doc/{doc_id}", status_code=303)

    @app.get("/legal/doc/{doc_id}/docx")
    def doc_docx(doc_id: int):
        res = st.get_analysis(doc_id)
        if res is None:
            return HTMLResponse("not found", status_code=404)
        data = build_docx(res)
        st.log("export_docx", f"doc {doc_id}")
        return Response(data, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        headers={"Content-Disposition": f'attachment; filename="report-{doc_id}.docx"'})

    @app.get("/legal/doc", response_class=HTMLResponse)
    def document(src: str = "", part: str = "", q: str = ""):
        """The whole document, anchored at the part the citation pointed to.

        Parts are matched by the `source#page.index` prefix of ref_id, so a citation stays valid
        as the archive grows — nothing depends on a chunk's position in the index.

        A chunk with no `ref_id` has no identity: `(c.ref_id or "").split("#")[0]` would map every
        such chunk to the same key "", so a blank `src` — or one that matched only ref_id-less
        chunks — would render an arbitrary mixture of unrelated documents as if they were one, with
        `chunks[0].title` naming only the first. Instead a chunk is only a candidate when it HAS a
        ref_id, and a blank/whitespace `src` is rejected outright rather than treated as a key that
        happens to match nothing (or worse, everything ref_id-less).

        `q` (optional): the query the lawyer arrived from, carried over from the search hit's
        "Открыть" link so the matched terms stay highlighted on the document page too — landing on
        a wall of text with no highlight wastes the trip that citation promised.
        """
        src = (src or "").strip()
        if not src:
            raise HTTPException(status_code=404, detail="документ не найден")
        chunks = [c for c in getattr(app.state.index, "chunks", [])
                  if c.ref_id and c.ref_id.split("#")[0] == src]
        if not chunks:
            raise HTTPException(status_code=404, detail="документ не найден")
        chunks.sort(key=lambda c: (c.page or 0, c.ref_id or ""))
        # ONE compiled alternation for the whole document, not one _re.sub per query word per
        # chunk — this route renders EVERY chunk, which is what made it the expensive one.
        hl = _Highlighter(q)
        blocks = []
        for c in chunks:
            cls = "hit current" if c.ref_id == part else "hit"
            # `c.text` is what BM25 scores: for a structure-aware part that is the clause with a
            # retrieval ANCHOR welded on, and the anchor is the sentence carrying a currency
            # amount — in a contract, usually clause 2's price. `c.quote` is the same span in the
            # document's OWN words. Showing the anchored string quoted clause 2's price under a
            # part cited «п. 4–6». `quote` is None when there is no anchor, and also when
            # ingest_docs split one doc across several windows (no honest span mapping exists
            # then), so fall back to the indexed text. Named `wording`, not `q`: `q` is the
            # lawyer's query in this scope.
            wording = c.text if c.quote is None else c.quote
            cite = html.escape(format_citation(c.title, c.page, clause_numbers_in(wording)))
            blocks.append(f'<div class="{cls}" id="{html.escape(c.ref_id or "")}">'
                          f'<span class="cite">{cite}</span>'
                          f'<div class="body">{hl.mark(wording)}</div></div>')
        title = html.escape(chunks[0].title or src)
        return _page(f'<div class="col results"><h2>{title}</h2>'
                     f'<div class="muted">{len(chunks)} фрагментов</div>'
                     f'{hl.notice()}'
                     f'<div style="margin-top:16px;">{"".join(blocks)}</div></div>')

    @app.get("/legal/draft", response_class=HTMLResponse)
    def draft_form():
        opts = "".join(f'<option value="{d["id"]}">{html.escape(d["source"])}</option>'
                       for d in st.list_documents() if d["analyzed"])
        body = f"""<div class="card"><h2>Составить документ</h2>
          <form action="/legal/draft" method="post">
            <div class="muted">Источник (необязательно): <select name="doc_id">
              <option value="">— без привязки —</option>{opts}</select></div>
            <p><b>Шаблон / что составить:</b><br>
              <textarea name="template" rows="4" style="width:100%;padding:9px;border:1px solid var(--line);border-radius:6px;"
                placeholder="Напр.: Протокол разногласий к договору поставки: п.2.2 (одностороннее изменение цены) исключить; п.4.2 ограничить неустойку 5%."></textarea></p>
            <p><b>Материалы (необязательно):</b><br>
              <textarea name="materials" rows="4" style="width:100%;padding:9px;border:1px solid var(--line);border-radius:6px;"
                placeholder="Вставьте относящиеся к делу условия/факты, если не выбран документ."></textarea></p>
            <button type="submit">Составить черновик</button>
          </form>
          <div class="muted" style="margin-top:8px;">Черновик готовит модель (на CPU это может занять минуты). Пробелы помечаются «[требует уточнения]». Итог проверяет юрист.</div>
        </div><div class="card muted"><a href="/">← На главную</a></div>"""
        return _page(body)

    @app.post("/legal/draft", response_class=HTMLResponse)
    def draft_do(template: str = Form(""), materials: str = Form(""), doc_id: str = Form("")):
        context = materials or ""
        if doc_id:
            a = st.get_analysis(int(doc_id)) if doc_id.isdigit() else None
            if a:
                context = (str(a.get("summary") or "") + "\n" + context).strip()
        text = draft_from_template(stream_fn, template, context) if template.strip() else "(укажите шаблон)"
        st.log("draft", f"doc={doc_id} template_chars={len(template)}")
        body = (f'<div class="card"><h2>Черновик документа</h2>'
                f'<pre style="white-space:pre-wrap;font:inherit;font-size:14px;line-height:1.5;">{html.escape(text)}</pre></div>'
                f'<div class="card muted"><a href="/legal/draft">← Составить ещё</a> · <a href="/">на главную</a></div>')
        return _page(body)

    app.state.store = st
    app.state.index = idx
    app.state.analyze = analyze_and_store      # exposed so folder-intake can reuse it
    app.state.seed = seed_archive              # startup intake and the route share ONE seed
    app.state.seed_paths = seed_paths
    app.state.last_seed = None
    app.state.seed_progress = None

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
        # The DOCX export path — i.e. exactly where a wrong clause's wording ends up inside a
        # document a lawyer sends out — so it must carry the source's OWN words, not the indexed
        # string with the retrieval anchor welded on. `Chunk.quote` is that span; it is None when
        # there is no anchor and when one doc was split across several index windows (no honest
        # span mapping), and then the indexed text already IS the source's words.
        wording = chunk.text if chunk.quote is None else chunk.quote
        app.state.buffer.add({"doc_id": chunk.ref_id, "title": chunk.title, "page": chunk.page,
                              "clause_nums": clause_numbers_in(wording), "text": wording})
        st.log("buffer_add", chunk.ref_id)
        return RedirectResponse("/legal/buffer", status_code=303)

    @app.get("/legal/buffer", response_class=HTMLResponse)
    def buffer_view():
        items = app.state.buffer.items()
        # Each item's own <form> closes before the next item's opens (siblings inside `blocks`,
        # which itself sits beside — never inside — the "Очистить всё" form below): none of these
        # are nested inside another <form>, which browsers would otherwise silently drop.
        blocks = "".join(
            f'<div class="hit"><span class="cite">'
            f'{html.escape(format_citation(i["title"], i["page"], i["clause_nums"]))}</span>'
            f'<div class="body">{html.escape(i["text"])}</div>'
            f'<div class="acts">'
            f'<form method="post" action="/legal/buffer/remove" style="display:inline">'
            f'<input type="hidden" name="doc_id" value="{html.escape(i["doc_id"] or "")}">'
            f'<button type="submit">Убрать</button></form></div></div>' for i in items)
        if items:
            clear_form = ('<form method="post" action="/legal/buffer/clear" style="display:inline">'
                          '<button type="submit">Очистить всё</button></form>')
            action = (f'<a href="/legal/buffer/export"><button>Выгрузить DOCX</button></a> '
                      f'{clear_form}')
        else:
            action = '<div class="muted">Буфер пуст.</div>'
        return _page(f'<div class="col results"><h2>Проект документа</h2>'
                     f'<div class="muted">Общий буфер команды: черновик — один на всех '
                     f'пользователей приложения в этой версии; двое юристов, работающих '
                     f'одновременно, увидят и соберут одни и те же фрагменты.</div>'
                     f'{blocks}{action}</div>')

    @app.post("/legal/buffer/remove")
    def buffer_remove(doc_id: str = Form(...)):
        # A doc_id already absent (someone else — this buffer is SHARED — clicked "Убрать" on the
        # same item first) is NOT an error: the caller's desired end state, this doc_id gone, already
        # holds. `FormulationBuffer.remove` is pop(doc_id, None) precisely so this is idempotent, the
        # same way buffer_add's dedup-by-doc_id already makes re-adding harmless.
        app.state.buffer.remove(doc_id)
        st.log("buffer_remove", doc_id)
        return RedirectResponse("/legal/buffer", status_code=303)

    @app.post("/legal/buffer/clear")
    def buffer_clear():
        app.state.buffer.clear()
        st.log("buffer_clear", "")
        return RedirectResponse("/legal/buffer", status_code=303)

    @app.get("/legal/buffer/export")
    def buffer_export():
        items = app.state.buffer.items()
        if not items:
            raise HTTPException(status_code=400, detail="буфер пуст")
        data = build_draft_docx("Проект документа", app.state.buffer.assemble())
        st.log("buffer_export", f"{len(items)} формулировок")
        filename = _draft_filename(app.state.buffer)
        return Response(content=data,
                        media_type="application/vnd.openxmlformats-officedocument."
                                   "wordprocessingml.document",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.get("/legal/search", response_class=HTMLResponse)
    def search(q: str = ""):
        hits_html = '<div class="muted">Введите запрос.</div>'
        if q.strip():
            _, links = retrieve_and_pack(idx, q, domain=[], fresh=False, budget_tokens=budget_tokens)
            st.log("search", q)
            if links:
                hits_html = "".join(
                    f'<div class="hit"><div>{html.escape(l.get("title") or l.get("ref_id") or "")}'
                    + (f' <span class="pill">стр. {l["page"]}</span>' if l.get("page") is not None else "")
                    + f'</div><div class="src">{html.escape(str(l.get("ref_id") or ""))}</div></div>'
                    for l in links)
            else:
                hits_html = '<div class="muted">Ничего не найдено.</div>'
        body = f"""<div class="card"><h2>Поиск: {html.escape(q)}</h2>
          <form action="/legal/search" method="get"><input type="text" name="q" value="{html.escape(q)}">
          <button>Искать</button></form></div>
          <div class="card">{hits_html}</div>
          <div class="card muted"><a href="/">← На главную</a></div>"""
        return _page(body)

    return app
