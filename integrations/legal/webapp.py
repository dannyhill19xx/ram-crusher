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
  GET  /legal/doc/{id}       stored risk report (render_report)
  GET  /legal/search?q=      semantic search over indexed documents (results with page citations)
  GET  /health
"""
import hashlib
import html
import os
import re as _re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response

from service.rag import build_index, retrieve_and_pack, search_clauses
from service.review import review_document
from service.structure import clause_numbers_in
from service.documents import extract, ingest_document, pages_to_docs
from service.draft import draft_from_template
from integrations.legal.auth import Auth, WRITE_ROLES
from integrations.legal.citation import format_citation
from integrations.legal.buffer import FormulationBuffer
from integrations.legal.doctypes import DOC_TYPES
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


def _highlight(text, query):
    """Wrap query words in <mark>. ESCAPES FIRST: document text is untrusted input, and this is a
    law firm's browser — a contract containing markup must never become live HTML."""
    out = html.escape(text)
    for word in {w for w in _re.findall(r"\w{3,}", query or "", _re.UNICODE)}:
        out = _re.sub(f"({_re.escape(html.escape(word))})", r"<mark>\1</mark>", out, flags=_re.I)
    return out


def _render_hit(hit, query):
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
            f'<div class="body">{_highlight(hit["text"], query)}</div>'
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


_SUPPORTED = (".pdf", ".docx", ".txt", ".md")


def scan_folder(app: FastAPI, folder: str) -> int:
    """Analyze supported documents in `folder` that aren't already known (by source name). Returns
    how many new documents were analyzed. Used for watched-folder / SMB-share intake at startup."""
    if not folder or not os.path.isdir(folder):
        return 0
    known = {d["source"] for d in app.state.store.list_documents()}
    n = 0
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith(_SUPPORTED) and name not in known:
            try:
                app.state.analyze(os.path.join(folder, name))
                n += 1
            except Exception as ex:                            # one bad file must not stop intake
                app.state.store.log("intake_error", f"{name}: {ex}")
    return n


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


def create_legal_app(stream_fn, *, store: LegalStore = None, index=None, upload_dir: str = ".",
                     embed_fns=None, budget_tokens: int = 500, preload=None,
                     users=None, password: str = None, secret: str = None) -> FastAPI:
    app = FastAPI(title="Legal appliance")
    # users: {username:(password,role)}; a bare password maps to one 'user' (role lawyer); else open.
    _users = dict(users) if users else ({"user": (password, "lawyer")} if password else {})
    auth = Auth(_users, secret)
    _WRITE_PATHS = ("/legal/analyze", "/legal/draft")
    st = store or LegalStore(":memory:")
    idx = index if index is not None else build_index([], embed_fns=embed_fns)
    os.makedirs(upload_dir, exist_ok=True)

    # Preload ready-made analyses (for a seeded demo / restore): each item is
    # {source, pages, result, docs?} — stored + (docs) added to the search index. No model needed.
    for item in (preload or []):
        did = st.add_document(item["source"], item.get("pages", 0))
        st.save_analysis(did, item["result"])
        if item.get("docs"):
            idx.ingest_docs(item["docs"])

    def analyze_and_store(path: str):
        # Parse once, then derive TWO views of the same document, because analysis and search want
        # opposite things:
        #  - `docs`       verbatim page chunks -> field extraction, and `full` for the review pass.
        #    These must stay literal: the structure-aware view prepends an identity anchor to every
        #    part, so joining it would repeat the contract number once per part in the text a lawyer
        #    is shown.
        #  - `index_docs` clause-split + anchored -> the search index only. Measured on multi-clause
        #    RU contracts: the answering clause reaches the prompt 0.375 -> 0.812 of the time at the
        #    same token cost (service/structure.py). No-op for unstructured or short documents.
        pages = extract(path)
        source = os.path.basename(path)
        docs = pages_to_docs(pages, source=source)
        index_docs = pages_to_docs(pages, source=source, structure_aware=True)
        res = analyze_document(docs, stream_fn)
        full = "\n".join(d.get("text", "") for d in docs)
        res["review"] = review_document(stream_fn, full)
        doc_id = st.add_document(res.get("source") or source, res.get("pages", 0))
        st.save_analysis(doc_id, res)
        st.log("analyze", f"{res.get('source')} -> doc {doc_id}")
        idx.ingest_docs(index_docs)                            # add to the search index
        return doc_id

    @app.middleware("http")
    async def guard(request, call_next):
        # session gate (only when users are configured); /login, /logout, /health stay open.
        if auth.enabled and request.url.path not in ("/login", "/logout", "/health"):
            cl = auth.claims(request.cookies.get(Auth.COOKIE))
            if not cl:
                return RedirectResponse("/login", status_code=303)
            if request.url.path in _WRITE_PATHS and cl["role"] not in WRITE_ROLES:
                return HTMLResponse(_page('<div class="card">Недостаточно прав: у роли «просмотр» нет '
                                          'доступа к загрузке и составлению. <a href="/">Назад</a></div>'),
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
        path = (_ASSETS / name).resolve()
        if _ASSETS.resolve() not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(path, media_type="text/css" if name.endswith(".css") else None)

    @app.get("/legal/documents", response_class=HTMLResponse)
    def documents_page():
        # Moved off "/" when search became the front door (spec §4.1) — the upload path and the
        # document list stay fully reachable, just no longer the first thing a lawyer sees.
        rows = "".join(
            f'<tr><td>{d["id"]}</td><td>{html.escape(d["source"])}</td><td>{d["pages"] or "—"}</td>'
            f'<td>{"✔" if d["analyzed"] else "—"}</td>'
            f'<td>{"<a href=/legal/doc/"+str(d["id"])+">отчёт</a>" if d["analyzed"] else ""}</td></tr>'
            for d in st.list_documents()) or '<tr><td colspan=5 class="muted">пока нет документов</td></tr>'
        body = f"""
        <div class="card muted"><a href="/">← Поиск по архиву</a></div>
        <div class="card"><h2>Загрузить договор на анализ</h2>
          <form action="/legal/analyze" method="post" enctype="multipart/form-data">
            <input type="file" name="file" accept=".pdf,.docx,.txt" required>
            <button type="submit">Проанализировать</button>
          </form>
          <div class="muted" style="margin-top:8px;">PDF / Word / текст. Обработка локально; данные не покидают контур.</div>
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

    @app.get("/", response_class=HTMLResponse)
    def home(q: str = "", kind: list[str] = Query(default=[])):
        store = app.state.index
        total = len(getattr(store, "chunks", []))
        # kinds=() means "no filter" to search_clauses (an empty set never narrows), which is
        # exactly "user checked nothing" -> unfiltered search. FastAPI repeats `kind` once per
        # checked box, so a multi-select is a UNION of kinds, not an intersection.
        kinds = tuple(kind)
        hits = search_clauses(store, q, k=10, kinds=kinds) if q and total else []
        if not total:
            body = ('<div class="empty"><h2>Архив пуст</h2>'
                    '<div class="drop">Перетащите папку с архивом документов<br>'
                    '<span class="muted">поиск заработает после индексации</span></div></div>')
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
                body = "".join(_render_hit(h, q) for h in hits)
            else:
                exact = "".join(_render_hit(h, q) for h in hits[:cut])
                rest = "".join(_render_hit(h, q) for h in hits[cut:])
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
              <div style="margin-top:16px;">{body}</div>
              <div class="muted" style="margin-top:24px;">
                Результаты — кандидаты для проверки юристом. Формулировки приведены дословно из архива.</div>
            </div>
            <div class="col related"><h3>Похожие документы</h3><div class="muted">—</div></div>
          </div>''')

    @app.post("/legal/analyze")
    async def analyze(file: UploadFile = File(...)):
        dest = os.path.join(upload_dir, os.path.basename(file.filename or "document"))
        with open(dest, "wb") as fh:
            fh.write(await file.read())
        st.log("upload", os.path.basename(dest))
        doc_id = analyze_and_store(dest)
        return RedirectResponse(f"/legal/doc/{doc_id}", status_code=303)

    @app.get("/legal/doc/{doc_id}", response_class=HTMLResponse)
    def doc(doc_id: int):
        res = st.get_analysis(doc_id)
        if res is None:
            return HTMLResponse(_page('<div class="card">Документ не найден. <a href="/">На главную</a></div>'), status_code=404)
        return HTMLResponse(render_report(res, docx_url=f"/legal/doc/{doc_id}/docx"))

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
        blocks = []
        for c in chunks:
            cls = "hit current" if c.ref_id == part else "hit"
            cite = html.escape(format_citation(c.title, c.page, clause_numbers_in(c.text)))
            blocks.append(f'<div class="{cls}" id="{html.escape(c.ref_id or "")}">'
                          f'<span class="cite">{cite}</span>'
                          f'<div class="body">{_highlight(c.text, q)}</div></div>')
        title = html.escape(chunks[0].title or src)
        return _page(f'<div class="col results"><h2>{title}</h2>'
                     f'<div class="muted">{len(chunks)} фрагментов</div>'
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
