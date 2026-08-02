"""The upload route: a document's IDENTITY, and what the route is allowed to do to the box.

Four defects were reproduced against `POST /legal/analyze` on 2026-08-01. All four are in the same
five lines, so they live in one file.

DEFECT 1 (critical) — `source` was `os.path.basename(file.filename)`, and `ref_id` is
`source#page.index`. Two genuinely different contracts both named "Договор поставки.pdf" (a 2024/
and a 2025/ folder; two lawyers uploading) therefore shared every ref_id. Measured: searching
МАЗУТА rendered the МАЗУТА clause, and clicking «Вставить в проект» put the ЦЕМЕНТА clause from
the OTHER contract into the buffer under the citation "Договор поставки.txt · стр. 1 · п. 1–2".
`/legal/doc?src=Договор поставки.txt` rendered both contracts merged as one 2-fragment document,
and the second upload silently overwrote the first on disk. That is the product's only real
promise — a verbatim quotation you can check against the document named beside it — failing
silently, in the direction that puts another client's confidential wording into an outgoing
document.

DEFECT 3 (high) — `analyze` was `async def` doing blocking work inline, so extraction, chunking,
the model pass and the full BM25 reindex all ran ON THE EVENT LOOP. Measured against real uvicorn:
`/health` baseline 1.7-2.4 ms; during a 1 MB .txt upload the worst `/health` took 2.6 s, 2 MB
6.3 s, 4 MB 15.5 s (the reviewer's slower box: 14.1 s / 73 s / 152 s). Every other lawyer queues,
and the Docker HEALTHCHECK (5 s timeout) flaps on an ordinary upload. `await file.read()` with no
argument also materialised the whole body in RAM, uncapped, on a box whose design rule is never to
swap.

DEFECT 4 (medium) — the body was written to `upload_dir/<basename>` BEFORE `extract()` checked the
extension. Measured: payload.exe, notes.zip and an extension-less `noext` all landed in the upload
directory and STAYED there after the route 500'd.

Path traversal via the filename is NOT possible and is not re-guarded: os.path.basename collapses
both separators (asserted once below so the claim is checked rather than believed).
"""
import io
import os
import re
import threading
import time

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient

from integrations.legal.store import LegalStore
from integrations.legal.webapp import create_legal_app

# Two genuinely different supply contracts that a real archive would hold under one name: the
# holding buys fuel oil on one and cement on the other.
MAZUT = ("Договор поставки № 11 от 12 января 2024 года. "
         "1. Поставщик обязуется поставить МАЗУТА в количестве пятисот тонн на склад покупателя. "
         "2. Оплата производится в течение десяти банковских дней с даты поставки партии.")
CEMENT = ("Договор поставки № 22 от 3 марта 2025 года. "
          "1. Поставщик обязуется поставить ЦЕМЕНТА в количестве трёхсот тонн на склад покупателя. "
          "2. Оплата производится в течение двадцати банковских дней с даты поставки партии.")

NAME = "Договор поставки.txt"          # the SAME filename for both


def _fake(system, context, question, max_tokens):
    yield "ok"


def _app(tmp_path, stream_fn=_fake, **kw):
    return create_legal_app(stream_fn, store=LegalStore(str(tmp_path / "l.db")),
                            upload_dir=str(tmp_path / "up"), **kw)


def _client(tmp_path, **kw):
    return TestClient(_app(tmp_path, **kw), raise_server_exceptions=False)


def _upload(client, name, body):
    return client.post("/legal/analyze",
                       files={"file": (name, body.encode("utf-8") if isinstance(body, str)
                                       else body, "text/plain")})


def _hits(html):
    """(citation, body, doc_id) per rendered search hit, in page order."""
    out = []
    for blk in re.findall(r'<div class="hit">.*?</div></div>', html, re.S):
        cite = re.search(r'<span class="cite">(.*?)</span>', blk, re.S)
        body = re.search(r'<div class="body">(.*?)</div>', blk, re.S)
        did = re.search(r'name="doc_id" value="(.*?)"', blk, re.S)
        out.append((cite.group(1) if cite else "", body.group(1) if body else "",
                    did.group(1) if did else ""))
    return out


def _buffer_items(html):
    return re.findall(r'<span class="cite">(.*?)</span><div class="body">(.*?)</div>', html, re.S)


# --------------------------------------------------------------- DEFECT 1: document identity

def test_two_contracts_with_the_same_filename_keep_separate_identities(tmp_path):
    """The reproduction, end to end: upload ЦЕМЕНТА then МАЗУТА under one filename, search
    МАЗУТА, click «Вставить в проект», and read what actually landed in the buffer."""
    c = _client(tmp_path)
    assert _upload(c, NAME, CEMENT).status_code == 200
    assert _upload(c, NAME, MAZUT).status_code == 200

    hits = _hits(c.get("/", params={"q": "МАЗУТА"}).text)
    assert hits, "the МАЗУТА contract is not searchable at all"
    cite, body, doc_id = hits[0]
    assert "МАЗУТА" in body, f"the search hit does not even render the МАЗУТА clause: {body[:200]}"
    assert "ЦЕМЕНТА" not in body

    assert c.post("/legal/buffer/add", data={"doc_id": doc_id}).status_code == 200
    items = _buffer_items(c.get("/legal/buffer").text)
    assert len(items) == 1
    buf_cite, buf_text = items[0]
    # THE defect: the citation was right and the text came from the other client's contract.
    assert "МАЗУТА" in buf_text, (
        f"the buffer received text from the WRONG contract under the citation {buf_cite!r}: "
        f"{buf_text[:200]}")
    assert "ЦЕМЕНТА" not in buf_text


def test_the_two_uploads_get_different_ref_ids(tmp_path):
    c = _client(tmp_path)
    _upload(c, NAME, CEMENT)
    _upload(c, NAME, MAZUT)
    refs = [ch.ref_id for ch in c.app.state.index.chunks]
    assert len(refs) == len(set(refs)), f"two documents share a ref_id: {refs}"
    sources = {(r or "").split("#")[0] for r in refs}
    assert len(sources) == 2, f"both contracts collapsed onto one source key: {sources}"


def test_the_document_view_shows_one_contract_not_both_merged(tmp_path):
    c = _client(tmp_path)
    _upload(c, NAME, CEMENT)
    _upload(c, NAME, MAZUT)
    # Follow the rendered «Открыть» link rather than guessing the identity scheme.
    html = c.get("/", params={"q": "МАЗУТА"}).text
    m = re.search(r'<a href="([^"]*/legal/doc\?[^"]*)"', html)
    assert m, "no «Открыть» link on the results page"
    href = m.group(1).replace("&amp;", "&")
    page = c.get(href)
    assert page.status_code == 200
    assert "МАЗУТА" in page.text
    assert "ЦЕМЕНТА" not in page.text, "the document view merged two unrelated contracts into one"


def test_the_second_upload_does_not_overwrite_the_first_on_disk(tmp_path):
    c = _client(tmp_path)
    _upload(c, NAME, CEMENT)
    _upload(c, NAME, MAZUT)
    up = tmp_path / "up"
    bodies = [p.read_text(encoding="utf-8") for p in up.rglob("*") if p.is_file()]
    assert len(bodies) == 2, f"one upload overwrote the other: {len(bodies)} file(s) on disk"
    assert any("МАЗУТА" in b for b in bodies) and any("ЦЕМЕНТА" in b for b in bodies)


def test_re_uploading_the_very_same_file_does_not_create_a_phantom_second_document(tmp_path):
    """Two lawyers sending the same PDF, or one clicking twice, is one document — not two rows,
    two on-disk copies and every clause indexed twice."""
    c = _client(tmp_path)
    first = _upload(c, NAME, MAZUT)
    again = _upload(c, NAME, MAZUT)
    assert first.status_code == 200 and again.status_code == 200
    docs = c.app.state.store.list_documents()
    assert len(docs) == 1, f"re-uploading one file produced {len(docs)} documents: {docs}"
    refs = [ch.ref_id for ch in c.app.state.index.chunks]
    assert len(refs) == len(set(refs)), f"the second upload duplicated every part: {refs}"
    on_disk = [p for p in (tmp_path / "up").rglob("*") if p.is_file()]
    assert len(on_disk) == 1, f"the same bytes were stored twice: {on_disk}"


def test_the_citation_a_lawyer_reads_is_still_the_plain_filename(tmp_path):
    """Whatever identity scheme distinguishes the two files must not leak into the citation: a
    lawyer checks "Договор поставки.txt · стр. 1", not a hash."""
    c = _client(tmp_path)
    _upload(c, NAME, MAZUT)
    cite = _hits(c.get("/", params={"q": "МАЗУТА"}).text)[0][0]
    assert cite.startswith("Договор поставки.txt · стр. 1"), cite


# -------------------------------------------- DEFECT 4: validate before writing, leave no debris

def _files_under(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


@pytest.mark.parametrize("name", ["payload.exe", "notes.zip", "noext"])
def test_an_unsupported_upload_is_refused_before_anything_touches_the_disk(tmp_path, name):
    c = _client(tmp_path)
    r = c.post("/legal/analyze", files={"file": (name, b"MZ\x90\x00 not a contract",
                                                 "application/octet-stream")})
    assert r.status_code == 415, f"{name} was not refused as an unsupported type"
    assert _files_under(tmp_path / "up") == [], (
        f"{name} was written into the upload directory anyway")


def test_a_document_that_cannot_be_parsed_leaves_no_debris(tmp_path):
    """A supported extension whose bytes are not that format — a renamed file, or a truncated
    transfer. The route must fail cleanly and not leave the unreadable body behind."""
    c = _client(tmp_path)
    r = c.post("/legal/analyze",
               files={"file": ("контракт.docx", b"this is not a zip container at all",
                               "application/vnd.openxmlformats-officedocument."
                               "wordprocessingml.document")})
    assert r.status_code == 400, f"expected a clean refusal, got {r.status_code}"
    assert _files_under(tmp_path / "up") == [], "the unreadable upload stayed on disk"
    assert c.app.state.store.list_documents() == []
    # Cleaning up after a failed upload must not take the upload directory with it: the identity
    # directory below it is fair game, upload_dir is the appliance's only writable volume.
    assert (tmp_path / "up").is_dir(), "cleanup deleted the upload directory itself"
    assert _upload(c, NAME, MAZUT).status_code == 200, "the route is unusable after one failure"


def test_a_supported_extension_is_matched_case_insensitively(tmp_path):
    assert _upload(_client(tmp_path), "ДОГОВОР.TXT", MAZUT).status_code == 200


def test_the_filename_cannot_walk_out_of_the_upload_directory(tmp_path):
    """Not a new guard — os.path.basename already collapses both separators. Asserted so the
    claim is checked rather than believed, and so nobody adds a redundant second guard."""
    c = _client(tmp_path)
    for name in ("../../evil.txt", r"..\..\evil.txt", "/etc/evil.txt"):
        assert _upload(c, name, MAZUT).status_code == 200
    outside = [p for p in tmp_path.rglob("evil.txt") if (tmp_path / "up") not in p.parents]
    assert outside == [], f"an upload escaped the upload directory: {outside}"


# ------------------------------- DEFECT 3: the blocking work must leave the event loop, bounded

def test_an_upload_larger_than_the_cap_is_refused(tmp_path):
    c = _client(tmp_path, max_upload_bytes=64 * 1024)
    r = _upload(c, "огромный.txt", "я" * 200_000)
    assert r.status_code == 413, f"an oversized upload was accepted ({r.status_code})"
    assert _files_under(tmp_path / "up") == [], "the oversized body was written before being refused"


def test_an_upload_at_the_cap_is_still_accepted(tmp_path):
    body = ("1. Поставщик обязуется поставить товар. " * 40)
    c = _client(tmp_path, max_upload_bytes=len(body.encode("utf-8")))
    assert _upload(c, "впритык.txt", body).status_code == 200


HEALTH_BUDGET = 0.5     # s. Baseline is ~2 ms; the Docker HEALTHCHECK timeout is 5 s.
UPLOAD_WORK = 2.0       # s of blocking CPU the fake model spends inside an analysis.


def test_an_upload_returns_without_waiting_for_the_model(tmp_path):
    """Restated 2026-08-02, after the analysis moved into a background queue.

    This test used to prove the analysis ran in the THREADPOOL rather than on the event loop, by
    showing the upload took >= 2 s while /health stayed fast. Its own vacuity guard caught the
    change: the upload now returns in ~35 ms because it no longer analyses at all -- it indexes,
    queues, and answers. That is strictly stronger than what was being asserted, so the assertion
    is inverted rather than deleted: an upload must NOT take model time.

    The long work still exists; it is just behind the queue now, and the test below covers it.
    """
    def slow_model(system, context, question, max_tokens):
        time.sleep(UPLOAD_WORK)
        yield "ok"

    app = _app(tmp_path, stream_fn=slow_model)
    c = TestClient(app)
    t = time.perf_counter()
    r = _upload(c, NAME, MAZUT)
    secs = time.perf_counter() - t
    assert r.status_code == 200
    assert secs < UPLOAD_WORK / 2, (
        f"the upload took {secs:.2f} s: it is waiting for the model instead of queueing the "
        f"analysis, which is how a 4 MB upload used to freeze the appliance for 152 s")
    assert c.get("/", params={"q": "мазут"}).status_code == 200, (
        "search must work the moment indexing finishes, whatever the queue is doing")


def test_health_stays_responsive_while_the_queue_analyses(tmp_path):
    """One event loop, the background worker chewing on a document, and `/health` measured.

    The blocking `stream_fn` stands in for the real pass (215-379 s on this box, measured). The
    worker is a plain thread, so the loop must stay free; if analysis ever creeps back onto it,
    the Docker HEALTHCHECK (5 s timeout, 3 retries) flaps on every ordinary document.
    """
    started = threading.Event()

    def slow_model(system, context, question, max_tokens):
        started.set()
        time.sleep(UPLOAD_WORK)
        yield "ok"

    app = _app(tmp_path, stream_fn=slow_model)
    result = {}

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://appliance",
                                     follow_redirects=True) as ac:
            r = await ac.post("/legal/analyze",
                              files={"file": (NAME, MAZUT.encode("utf-8"), "text/plain")},
                              timeout=120)
            assert r.status_code == 200
            assert started.wait(timeout=10), (
                "the queue never reached the model -- this test would pass vacuously")
            worst = 0.0
            for _ in range(5):
                t = time.perf_counter()
                h = await ac.get("/health", timeout=120)
                worst = max(worst, time.perf_counter() - t)
                assert h.status_code == 200
                await anyio.sleep(0.05)
            result["worst_health"] = worst

    anyio.run(scenario)
    assert result["worst_health"] < HEALTH_BUDGET, (
        f"/health took {result['worst_health']:.2f} s while the queue was analysing "
        f"(baseline ~0.002 s): the blocking work is back on the event loop")
