from fastapi.testclient import TestClient

from integrations.legal.store import LegalStore
from integrations.legal.webapp import create_legal_app, scan_folder

_CONTRACT = ("Договор поставки. Заказчик уплачивает неустойку 1% за день просрочки. "
             "Согласно п. 9.9 стороны несут ответственность.")


def _fake(system, context, question, max_tokens):
    if "выжимку фрагмента" in question:
        yield "суть про поставку и неустойку"
    elif "Объедини выжимки" in question:
        yield "Ключевые моменты: поставка, неустойка."
    elif "Верни JSON" in question:
        yield '{"тип_договора":"поставка","сумма":null}'
    elif "рисковые условия" in question:
        yield "- Неустойка без предела (п. 1)"
    elif "ошибки и нестыковки" in question:
        yield "- Ссылка на п. 9.9 (проверить)"
    elif "Составь проект" in question:
        yield "ПРОТОКОЛ РАЗНОГЛАСИЙ\n1. Пункт 2.2 исключить. [требует уточнения]"
    else:
        yield ""


def _client(tmp_path):
    app = create_legal_app(_fake, store=LegalStore(str(tmp_path / "l.db")),
                           upload_dir=str(tmp_path / "up"))
    return TestClient(app)


def test_home_renders_upload_and_search(tmp_path):
    # "/" is now the search-first front door (tests/test_search_ui.py); the upload form and
    # document list moved to /legal/documents, still fully reachable and linked from "/".
    r = _client(tmp_path).get("/legal/documents")
    assert r.status_code == 200
    assert "Загрузить договор" in r.text and "Поиск по документам" in r.text
    assert "пока нет документов" in r.text


def test_upload_analyze_then_report_and_listing(tmp_path):
    client = _client(tmp_path)
    r = client.post("/legal/analyze",
                    files={"file": ("dogovor.txt", _CONTRACT.encode("utf-8"), "text/plain")})
    assert r.status_code == 200                       # followed 303 -> report page
    assert "Отчёт по рискам и условиям" in r.text     # render_report
    assert "поставка" in r.text                        # card field
    assert "форс-мажор" in r.text                      # deterministic missing-clause
    assert "п. 9.9" in r.text                          # deterministic broken-reference
    assert "Скачать DOCX" in r.text and "window.print()" in r.text   # export/print affordances
    docx = client.get("/legal/doc/1/docx")
    assert docx.status_code == 200 and docx.content[:2] == b"PK"      # downloadable .docx
    assert "wordprocessingml" in docx.headers["content-type"]
    docs_page = client.get("/legal/documents").text        # document list moved off "/"
    assert "dogovor.txt" in docs_page and "✔" in docs_page  # listed as analyzed


def test_search_returns_hits_with_citation(tmp_path):
    client = _client(tmp_path)
    client.post("/legal/analyze",
                files={"file": ("dogovor.txt", _CONTRACT.encode("utf-8"), "text/plain")})
    r = client.get("/legal/search", params={"q": "неустойка просрочка"})
    assert r.status_code == 200
    assert "dogovor.txt" in r.text and "стр. 1" in r.text   # hit + page citation


def test_draft_form_and_generate(tmp_path):
    client = _client(tmp_path)
    assert "Составить документ" in client.get("/legal/draft").text          # form
    r = client.post("/legal/draft", data={"template": "Протокол разногласий к договору",
                                           "materials": "п.2.2 одностороннее изменение цены"})
    assert r.status_code == 200
    assert "ПРОТОКОЛ РАЗНОГЛАСИЙ" in r.text and "требует уточнения" in r.text


def test_home_links_to_draft(tmp_path):
    # The draft link lives on the document/upload page now; "/" is the search screen.
    assert "/legal/draft" in _client(tmp_path).get("/legal/documents").text


def test_unknown_doc_is_404(tmp_path):
    r = _client(tmp_path).get("/legal/doc/9999")
    assert r.status_code == 404 and "не найден" in r.text


def test_health(tmp_path):
    assert _client(tmp_path).get("/health").json()["status"] == "ok"


def test_preload_seeds_document_report_and_search(tmp_path):
    result = {"source": "seed.pdf", "pages": 2,
              "card": {"тип_договора": "поставка"},
              "risks": {"flags": ["риск"], "missing_protections": ["форс-мажор"]},
              "review": {"broken_references": [], "issues": []}, "summary": "выжимка"}
    docs = [{"kind": "doc", "ref_id": "seed.pdf#p1", "domain_id": "", "title": "seed.pdf",
             "text": "договор поставки с неустойкой", "page": 1}]
    app = create_legal_app(_fake, store=LegalStore(str(tmp_path / "l.db")),
                           upload_dir=str(tmp_path / "up"),
                           preload=[{"source": "seed.pdf", "pages": 2, "result": result, "docs": docs}])
    client = TestClient(app)
    assert "seed.pdf" in client.get("/legal/documents").text         # listed, no model call
    assert "Отчёт по рискам" in client.get("/legal/doc/1").text      # seeded report
    assert "seed.pdf" in client.get("/legal/search", params={"q": "неустойка"}).text  # indexed


def test_folder_intake_scans_new_only(tmp_path):
    # Startup intake now INDEXES for search instead of running a full model analysis per document
    # (see webapp.scan_folder and tests/test_archive_seed.py); the counting contract is unchanged.
    folder = tmp_path / "intake"; folder.mkdir()
    (folder / "a.txt").write_text(_CONTRACT, encoding="utf-8")
    (folder / "b.txt").write_text(_CONTRACT, encoding="utf-8")
    app = create_legal_app(_fake, store=LegalStore(str(tmp_path / "l.db")),
                           upload_dir=str(tmp_path / "up"))
    assert scan_folder(app, str(folder)) == 2         # both indexed
    assert scan_folder(app, str(folder)) == 0         # unchanged -> skipped
    assert len(app.state.store.list_documents()) == 2
