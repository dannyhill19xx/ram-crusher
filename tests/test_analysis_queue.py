"""Risk analysis runs itself, in a queue, and says where it is.

Clicking «Анализ рисков» once per document is work a machine should do. It cannot simply run on
the seed, though: measured on the dev box with the 7B, one analysis is 215-379 s, and the model
calls CANNOT overlap -- `model_lock` exists because two concurrent inferences segfaulted the
process. Fifteen documents is therefore over an hour and the pilot's several hundred is more than
a day, which is exactly what the old blocking startup scan did wrong.

So: index immediately, queue the analyses, run them one at a time behind the page, and tell the
reader where the queue is. A ring with no numbers cannot distinguish progress from a hang on an
hour-long job, so the ring never appears without a sentence beside it.
"""
import threading
import time

from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app


def _fake(calls=None):
    def fn(system, context, question, max_tokens):
        if calls is not None:
            calls.append(question)
        yield "{}" if "Верни JSON" in question else "разбор"
    return fn


def _app(tmp_path, stream_fn=None, **kw):
    up = tmp_path / "uploads"
    up.mkdir(exist_ok=True)
    return create_legal_app(stream_fn or _fake(), upload_dir=str(up), **kw)


def _upload(c, name, text):
    return c.post("/legal/analyze", files={"file": (name, text.encode("utf-8"), "text/plain")})


CONTRACT = ("ДОГОВОР ПОСТАВКИ № 1\n"
            "1. Предметом договора является поставка товара покупателю.\n"
            "2. Стоимость товара составляет 250000 рублей.\n"
            "3. Срок поставки тридцать дней с момента оплаты.\n"
            "4. Неустойка составляет 0.1 процента за день просрочки.\n")


def _settle(app, timeout=20):
    """Wait for the background queue to finish, so a test asserts a settled state rather than
    racing the worker."""
    end = time.time() + timeout
    while time.time() < end:
        w = app.state.__dict__.get("_state", {})
        if not app.state.enqueue_analysis([]):      # cheap no-op; keeps the API in one place
            pass
        r = TestClient(app).get("/legal/analysis/status").json()
        if not r["running"]:
            return r
        time.sleep(0.05)
    raise AssertionError("the analysis queue never drained")


def test_the_status_endpoint_reports_an_idle_queue(tmp_path):
    c = TestClient(_app(tmp_path))
    s = c.get("/legal/analysis/status").json()
    assert s["running"] is False and s["total"] == 0
    assert "sentence" in s and s["sentence"]


def test_the_queue_progress_line_carries_numbers_not_just_motion(tmp_path):
    """A ring alone cannot be told apart from a hang on an hour-long queue."""
    app = _app(tmp_path)
    c = TestClient(app)
    _upload(c, "a.txt", CONTRACT)
    _settle(app)
    s = c.get("/legal/analysis/status").json()
    assert isinstance(s["done"], int) and isinstance(s["total"], int)
    assert isinstance(s["eta_seconds"], int)


def test_opening_an_unanalysed_document_queues_it_and_shows_the_waiting_page(tmp_path):
    """Blocking the reader for minutes, or 404-ing a document that exists, are both wrong."""
    started = threading.Event()
    release = threading.Event()

    def slow(system, context, question, max_tokens):
        started.set()
        release.wait(timeout=30)
        yield "{}" if "Верни JSON" in question else "разбор"

    app = _app(tmp_path, stream_fn=slow)
    c = TestClient(app)
    try:
        _upload(c, "a.txt", CONTRACT)
        doc_id = app.state.store.list_documents()[0]["id"]
        page = c.get(f"/legal/doc/{doc_id}")
        assert page.status_code == 200, "an indexed document must not 404 before it is analysed"
        assert "Анализ рисков готовится" in page.text
        assert 'class="ring"' in page.text, "no progress indicator on the waiting page"
        assert "доступен в поиске" in page.text, (
            "the page must say search already works, or the reader thinks nothing is usable yet")
    finally:
        release.set()


def test_the_waiting_page_polls_without_reaching_outside_the_contour(tmp_path):
    """The appliance is air-gapped. The first script in this app must not change that."""
    release = threading.Event()

    def slow(system, context, question, max_tokens):
        release.wait(timeout=30)
        yield "разбор"

    app = _app(tmp_path, stream_fn=slow)
    c = TestClient(app)
    try:
        _upload(c, "a.txt", CONTRACT)
        doc_id = app.state.store.list_documents()[0]["id"]
        page = c.get(f"/legal/doc/{doc_id}").text
        assert "/legal/analysis/status" in page, "the page does not poll anything"
        assert "http://" not in page and "https://" not in page
        assert "//" not in page.split("<script>")[-1].split("</script>")[0].replace(
            "// ", "").replace("//legal", ""), "the script fetches from somewhere external"
    finally:
        release.set()


def test_status_reports_readiness_for_one_document(tmp_path):
    app = _app(tmp_path)
    c = TestClient(app)
    _upload(c, "a.txt", CONTRACT)
    _settle(app)
    doc_id = app.state.store.list_documents()[0]["id"]
    s = c.get("/legal/analysis/status", params={"doc": doc_id}).json()
    assert s["ready"] is True
    assert c.get(f"/legal/doc/{doc_id}").text.count("Отчёт по рискам") == 1


def test_a_document_whose_file_vanished_is_not_retried_forever(tmp_path):
    """The waiting page reloads when a document is abandoned and the route re-queues on open.
    Without a permanent-failure record those two make a retry loop that burns the CPU the queue
    exists to ration."""
    app = _app(tmp_path)
    c = TestClient(app)
    _upload(c, "a.txt", CONTRACT)
    _settle(app)
    doc_id = app.state.store.list_documents()[0]["id"]

    # Forget the analysis and destroy the source, i.e. the state after a file is deleted.
    app.state.store.save_analysis(doc_id, None) if hasattr(app.state.store, "save_analysis") else None
    for p in (tmp_path / "uploads").rglob("*"):
        if p.is_file():
            p.unlink()

    before = c.get("/legal/analysis/status").json()["failed"]
    for _ in range(3):
        c.get(f"/legal/doc/{doc_id}")
        time.sleep(0.05)
    _settle(app)
    after = c.get("/legal/analysis/status").json()["failed"]
    assert after - before <= 1, (
        f"a document with no source file was retried {after - before} times; the queue is looping")


def test_one_bad_document_does_not_stop_the_others(tmp_path):
    boom = {"n": 0}

    def flaky(system, context, question, max_tokens):
        boom["n"] += 1
        if boom["n"] == 1:
            raise RuntimeError("модель упала")
        yield "{}" if "Верни JSON" in question else "разбор"

    app = _app(tmp_path, stream_fn=flaky)
    c = TestClient(app)
    _upload(c, "a.txt", CONTRACT)
    _upload(c, "b.txt", CONTRACT.replace("№ 1", "№ 2"))
    _settle(app)
    s = c.get("/legal/analysis/status").json()
    assert s["done"] >= 1, "a failing document took the whole queue down with it"


def test_no_worker_thread_is_left_running_when_the_queue_is_empty(tmp_path):
    """The app is constructed hundreds of times across this suite; a parked worker per app would
    leak threads for the whole run."""
    before = threading.active_count()
    app = _app(tmp_path)
    c = TestClient(app)
    _upload(c, "a.txt", CONTRACT)
    _settle(app)
    time.sleep(0.3)
    assert threading.active_count() <= before + 1, (
        "the analysis worker is still alive with nothing to do")
