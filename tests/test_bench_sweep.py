"""Tests for `bench.sweep` — the engine auto-tuner.

The sweep's whole job is to isolate ONE knob per cell, so it has to (1) forward per-cell
args to the right engine without dropping them and (2) refuse to sweep a knob the target
engine can't act on. The second is load-bearing: `run_gen(engine="native")` silently ignores
`n_batch`/`n_ubatch`/`kv_type` etc. because llama-bench takes those as CLI flags, and a
sweep that silently produced identical cells for different-looking configs would look like a
finding ("kv_type doesn't matter!") that is really a wiring bug.
"""
import pytest

from bench import sweep


def _make_stub_run_gen(monkeypatch):
    """Replace suites.run_gen with a stub that records the kwargs it saw and returns a
    deterministic metric shape. Returns the recorder list."""
    calls = []

    def _fake_run_gen(model_path, **kw):
        calls.append({"model_path": model_path, **kw})
        return {
            "prefill_tps": {"best": 100.0, "median": 95.0, "worst": 90.0,
                             "n": 1, "samples": [100.0]},
            "decode_tps": {"best": 20.0, "median": 19.0, "worst": 18.0,
                             "n": 1, "samples": [20.0]},
            "ttft_s": {"best": 0.5, "median": 0.6, "worst": 0.7,
                        "n": 1, "samples": [0.5]},
        }

    monkeypatch.setattr(sweep.suites, "run_gen", _fake_run_gen)
    return calls


def test_python_engine_is_the_default_and_is_forwarded():
    """A sweep without --engine still runs and forwards engine='python' to suites."""
    calls = []

    def _fake_run_gen(model_path, **kw):
        calls.append(kw)
        return {"prefill_tps": {"best": 1.0, "median": 1.0, "worst": 1.0, "n": 1,
                                 "samples": [1.0]},
                "decode_tps": {"best": 1.0, "median": 1.0, "worst": 1.0, "n": 1,
                                 "samples": [1.0]},
                "ttft_s": {"best": 1.0, "median": 1.0, "worst": 1.0, "n": 1,
                             "samples": [1.0]}}

    import bench.suites as _suites
    _orig = _suites.run_gen
    _suites.run_gen = _fake_run_gen
    try:
        cells = sweep.run("m.gguf", {"threads": [4]})
    finally:
        _suites.run_gen = _orig
    assert len(cells) == 1
    assert calls[0]["engine"] == "python"


def test_native_engine_is_threaded_through_to_run_gen(monkeypatch):
    """--engine native + --native-arg lands on run_gen(engine='native', extra_args=(...))."""
    calls = _make_stub_run_gen(monkeypatch)
    cells = sweep.run("m.gguf", {"threads": [4, 8]}, engine="native",
                      llama_bench_bin="/opt/llama-bench",
                      extra_args=("--load-mode", "none"))
    assert len(cells) == 2
    assert calls[0]["engine"] == "native"
    assert calls[0]["llama_bench_bin"] == "/opt/llama-bench"
    assert calls[0]["extra_args"] == ("--load-mode", "none")
    assert calls[0]["threads"] == 4
    assert calls[1]["threads"] == 8


def test_native_engine_rejects_a_grid_key_it_cannot_act_on():
    """The native backend silently ignores n_batch/n_ubatch/kv_type on its way to
    llama-bench, so a native sweep over those knobs would produce identical cells with
    different-looking labels — a wiring bug that looks like a finding. Refuse it."""
    with pytest.raises(ValueError) as info:
        sweep.run("m.gguf", {"threads": [4], "n_ubatch": [128, 512]}, engine="native")
    msg = str(info.value)
    assert "n_ubatch" in msg
    assert "--native-arg" in msg          # the message points at the workaround


def test_native_engine_accepts_a_threads_only_grid(monkeypatch):
    """`threads` is the one universal knob and must not trip the native-grid validator."""
    _make_stub_run_gen(monkeypatch)
    cells = sweep.run("m.gguf", {"threads": [1, 2, 4]}, engine="native")
    assert [c["config"]["threads"] for c in cells] == [1, 2, 4]
    assert all(c["error"] is None for c in cells)


def test_python_engine_still_accepts_multi_key_grids(monkeypatch):
    """The native restriction must not spill onto the python engine — python takes n_batch,
    n_ubatch, kv_type etc. as real Llama kwargs, and sweeping them is the reason sweep
    exists in the first place."""
    calls = _make_stub_run_gen(monkeypatch)
    cells = sweep.run("m.gguf", {"threads": [4], "n_ubatch": [128, 512]},
                       engine="python")
    assert len(cells) == 2
    for c, expected in zip(cells, [128, 512]):
        assert c["config"]["n_ubatch"] == expected
    assert calls[0]["engine"] == "python"


def test_format_report_survives_a_native_cell_with_no_ttft(monkeypatch):
    """llama-bench does not report first-token latency (only steady-state prefill t/s), so a
    native cell has prefill_tps and decode_tps but no ttft_s key. The report table must
    print 'n/a' in that column rather than KeyError-ing on the whole sweep's output."""
    cell = {
        "config": {"threads": 4},
        "metrics": {
            "prefill_tps": {"best": 60.0, "median": 58.0, "worst": 55.0, "n": 1,
                             "samples": [60.0]},
            "decode_tps": {"best": 15.0, "median": 14.5, "worst": 14.0, "n": 1,
                             "samples": [15.0]},
            # no ttft_s — the native shape
        },
        "error": None,
    }
    out = sweep.format_report([cell])
    assert "threads=4" in out
    assert "n/a" in out                    # ttft column filled with n/a, not blown up
    assert "60.00" in out and "15.00" in out


def test_format_report_still_prints_ttft_for_python_cells():
    """Python cells still carry ttft_s (measured, not derived), and the report continues
    to show it — the n/a fallback is only for engines that don't measure it."""
    cell = {
        "config": {"threads": 4},
        "metrics": {
            "prefill_tps": {"best": 60.0, "median": 58.0, "worst": 55.0, "n": 1,
                             "samples": [60.0]},
            "decode_tps": {"best": 15.0, "median": 14.0, "worst": 13.0, "n": 1,
                             "samples": [15.0]},
            "ttft_s": {"best": 0.42, "median": 0.5, "worst": 0.6, "n": 1,
                        "samples": [0.42]},
        },
        "error": None,
    }
    out = sweep.format_report([cell])
    assert "0.42" in out
    assert "n/a" not in out
