"""Legal appliance — self-contained on-prem web application.

Composes the domain-agnostic core (service.rag search index) with the legal pipeline
(integrations.legal: analyze_document, review, render_report) behind a server-rendered UI (no
external CDN — works offline in the customer's contour). One factory, model injected via stream_fn,
so it's testable with a fake and runs on any backend.

Endpoints:
  GET  /                     home: upload form + search + document list
  POST /legal/analyze        upload a document -> ingest, analyze, index, store -> report
  GET  /legal/doc/{id}       stored risk report (render_report)
  GET  /legal/search?q=      semantic search over indexed documents (results with page citations)
  GET  /health
"""
import html
import os

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from service.rag import build_index, retrieve_and_pack
from service.review import review_document
from service.documents import extract, ingest_document, pages_to_docs
from service.draft import draft_from_template
from integrations.legal.auth import Auth, WRITE_ROLES
from integrations.legal.docx_export import build_docx
from integrations.legal.pipeline import analyze_document
from integrations.legal.report import render_report
from integrations.legal.store import LegalStore

_CSS = """<style>
:root{--navy:#14243f;--slate:#5c6b7f;--gold:#b0894f;--mist:#f5f7fa;--line:#e3e8ef;}
*{box-sizing:border-box;} body{font-family:"Segoe UI",Arial,sans-serif;color:#1f2833;margin:0;background:#eef1f5;}
.wrap{max-width:1100px;margin:0 auto;padding:0 0 40px;}
.top{background:linear-gradient(135deg,#14243f,#0c1626);color:#fff;padding:22px 34px;}
.top h1{font-family:Georgia,serif;font-size:23px;} .top .s{color:#9fb0c6;font-size:13px;margin-top:4px;}
.card{background:#fff;margin:22px 34px;padding:22px 26px;border-radius:10px;box-shadow:0 2px 12px rgba(20,36,63,.06);}
h2{font-family:Georgia,serif;color:var(--navy);font-size:17px;margin:0 0 12px;}
input,button{font:inherit;} input[type=text]{width:70%;padding:9px 12px;border:1px solid var(--line);border-radius:6px;}
input[type=file]{padding:8px 0;} button{background:var(--navy);color:#fff;border:0;border-radius:6px;padding:9px 18px;cursor:pointer;}
button:hover{background:#1d3357;} table{border-collapse:collapse;width:100%;font-size:14px;} td,th{text-align:left;padding:8px 6px;border-bottom:1px solid var(--line);}
th{color:var(--slate);font-family:Georgia,serif;} a{color:#1d3357;} .muted{color:var(--slate);font-size:13px;}
.hit{border-left:3px solid var(--gold);padding:8px 12px;margin:8px 0;background:var(--mist);border-radius:0 6px 6px 0;}
.hit .src{color:var(--slate);font-size:12px;} .pill{background:#eef1f5;color:var(--slate);border-radius:4px;padding:1px 7px;font-size:12px;}
</style>"""


def _page(body: str) -> str:
    return (f'<!doctype html><html lang="ru"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Юридический ассистент</title>{_CSS}</head><body><div class="wrap">'
            f'<div class="top"><h1>Юридический ассистент</h1>'
            f'<div class="s">Анализ договоров и поиск по документам · на вашем сервере</div></div>'
            f'{body}</div></body></html>')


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

    @app.get("/", response_class=HTMLResponse)
    def home():
        rows = "".join(
            f'<tr><td>{d["id"]}</td><td>{html.escape(d["source"])}</td><td>{d["pages"] or "—"}</td>'
            f'<td>{"✔" if d["analyzed"] else "—"}</td>'
            f'<td>{"<a href=/legal/doc/"+str(d["id"])+">отчёт</a>" if d["analyzed"] else ""}</td></tr>'
            for d in st.list_documents()) or '<tr><td colspan=5 class="muted">пока нет документов</td></tr>'
        body = f"""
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
