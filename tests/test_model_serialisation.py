"""One model call at a time.

`llama_cpp.Llama` is one object with one shared scratch buffer and is not thread-safe. Moving the
upload analysis into `run_in_threadpool` -- the correct fix for a 4 MB upload freezing the event
loop for 152 s -- made concurrent entry possible for the first time, and nothing serialised it.

Reproduced 2026-08-02 against the running appliance with the real 7B model: two analyses fired one
second apart killed the process in about a second, both connections dropped, exit code 139
(SIGSEGV). An earlier occurrence under a real user surfaced as
`GGML_ASSERT(src1_ptr + src1_col_stride * nrows <= params->wdata + params->wsize) failed` in
ggml-cpu/repack.cpp. Different symptom, same cause.

These tests use a stand-in `stream_fn` that reports whether a second caller entered while the first
was inside, so the guarantee is checked in milliseconds instead of the ~300 s a real analysis takes.
"""
import threading
import time

import pytest
from fastapi.testclient import TestClient

from integrations.legal.webapp import create_legal_app


class ConcurrencyWitness:
    """A fake model that records whether two callers were ever inside it at once."""

    def __init__(self, dwell=0.15):
        self.dwell = dwell
        self.inside = 0
        self.max_inside = 0
        self.calls = 0
        self._guard = threading.Lock()

    def __call__(self, system, context, question, max_tokens=None):
        with self._guard:
            self.inside += 1
            self.calls += 1
            self.max_inside = max(self.max_inside, self.inside)
        try:
            time.sleep(self.dwell)          # the window a real inference leaves wide open
            yield "ок"
        finally:
            with self._guard:
                self.inside -= 1


def _app(witness):
    return create_legal_app(witness, upload_dir=".")


def test_two_callers_never_enter_the_model_at_once():
    """The core guarantee. Calls the wrapped stream_fn the factory installed, so this fails if the
    lock is removed no matter which route is added later."""
    w = ConcurrencyWitness()
    app = _app(w)
    fn = app.state.stream_fn

    threads = [threading.Thread(target=lambda: fn("s", "c", "q", 8)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert w.calls == 6, "the stand-in model was not actually exercised"
    assert w.max_inside == 1, (
        f"{w.max_inside} callers were inside llama_cpp at the same time; the Llama object is not "
        f"thread-safe and this is what segfaulted the appliance")


def test_the_wrapper_still_returns_the_whole_output():
    """Serialising must not truncate or swallow the model's answer."""
    def three_chunks(system, context, question, max_tokens=None):
        yield "раз "
        yield "два "
        yield "три"

    app = _app(three_chunks)
    assert "".join(app.state.stream_fn("s", "c", "q", 8)) == "раз два три"


def test_a_model_call_is_reiterable_because_it_is_materialised():
    """Callers that iterate twice must not get an empty second pass -- a generator would give one,
    and the lock's release would then depend on garbage collection rather than the call ending."""
    app = _app(lambda s, c, q, m=None: iter(["ответ"]))
    out = app.state.stream_fn("s", "c", "q", 8)
    assert "".join(out) == "ответ"
    assert "".join(out) == "ответ", "the result is consumed on first read; it must be a sequence"


def test_the_lock_is_released_when_the_model_raises():
    """A model that throws must not leave the appliance permanently unable to answer."""
    calls = {"n": 0}

    def flaky(system, context, question, max_tokens=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("модель упала")
        yield "восстановились"

    app = _app(flaky)
    with pytest.raises(RuntimeError):
        app.state.stream_fn("s", "c", "q", 8)
    assert "".join(app.state.stream_fn("s", "c", "q", 8)) == "восстановились", (
        "the lock was not released after the model raised: the appliance is wedged")


def test_health_stays_responsive_while_a_model_call_holds_the_lock():
    """Serialising must not undo the threadpool fix: a queued caller waits in its own thread, the
    event loop keeps serving."""
    w = ConcurrencyWitness(dwell=1.0)
    app = _app(w)
    client = TestClient(app)
    fn = app.state.stream_fn

    hog = threading.Thread(target=lambda: fn("s", "c", "q", 8))
    hog.start()
    time.sleep(0.1)
    try:
        t = time.perf_counter()
        r = client.get("/health")
        elapsed = time.perf_counter() - t
        assert r.status_code == 200
        assert elapsed < 0.5, (
            f"/health took {elapsed:.2f} s while the model lock was held; the block is back on "
            f"the event loop")
    finally:
        hog.join()
