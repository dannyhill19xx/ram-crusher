"""Tests for the native `llama-bench` backend (bench.llama_bench).

The tests live entirely on captured JSON (`tests/fixtures/llama_bench_output.json` and
`…_stderr.txt`), so they exercise the parser and dispatch without needing the release
binary on the test host — which is exactly the point of the backend existing separately
from the harness. If llama.cpp reflows its JSON shape, one of these tests fails loudly
instead of the daily loop reporting silently wrong numbers.
"""
import json
import os
from pathlib import Path

import pytest

from bench import cli, llama_bench, store, suites

FIXTURES = Path(__file__).parent / "fixtures"
LB_JSON = FIXTURES / "llama_bench_output.json"
LB_STDERR = FIXTURES / "llama_bench_stderr.txt"


def test_parse_output_produces_prefill_and_decode_from_captured_json():
    """A real llama-bench -o json output has two tests: one prefill (n_prompt>0, n_gen=0)
    and one decode (n_prompt=0, n_gen>0). The parser must split them into the harness's
    two speed metrics with the raw per-repeat samples preserved for a best-of-N read.
    """
    stdout = LB_JSON.read_text(encoding="utf-8")
    stderr = LB_STDERR.read_text(encoding="utf-8")
    out = llama_bench.parse_output(stdout, stderr)
    assert set(out) >= {"prefill_tps", "decode_tps", "_backend"}
    pf, dc = out["prefill_tps"], out["decode_tps"]
    # Two repeats -> two samples per metric, preserved verbatim.
    assert pf["n"] == 2 and dc["n"] == 2
    assert pf["samples"] == [73.1788, 220.82]
    assert dc["samples"] == [59.2427, 63.1567]
    # `best` follows higher_is_better=True for throughput.
    assert pf["best"] == 220.82 and dc["best"] == 63.1567
    # stderr's "loaded CPU backend from …ggml-cpu-icelake.dll" line is the whole reason for
    # this backend. It must land in the backend info; a run against ggml-cpu-avx2.dll would
    # look identical without this.
    assert "cpu_dll" in out["_backend"]
    assert out["_backend"]["cpu_dll"].endswith("ggml-cpu-icelake.dll")
    assert out["_backend"]["build_number"] == 10176
    assert out["_backend"]["cpu_info"].startswith("11th Gen")


def test_parse_output_handles_pg_paired_tests_separately():
    """A -pg P,G test (paired prefill+decode) should not silently fold into either speed
    metric — its avg_ts is a combined rate that is not comparable to either axis.
    """
    faux = json.dumps([
        {"n_prompt": 128, "n_gen": 32, "samples_ts": [40.0, 41.0], "avg_ts": 40.5}
    ])
    out = llama_bench.parse_output(faux, "")
    assert "prefill_tps" not in out and "decode_tps" not in out
    assert out["pg_tests"] and out["pg_tests"][0]["n_prompt"] == 128


def test_parse_output_falls_back_to_avg_ts_when_samples_missing():
    """Older / non-`-r` runs may only carry avg_ts. Use it rather than reporting nothing —
    a single-sample metric is honest ("n=1") and still comparable.
    """
    faux = json.dumps([
        {"n_prompt": 128, "n_gen": 0, "avg_ts": 50.0},
        {"n_prompt": 0, "n_gen": 16, "avg_ts": 20.0},
    ])
    out = llama_bench.parse_output(faux, "")
    assert out["prefill_tps"]["samples"] == [50.0]
    assert out["decode_tps"]["samples"] == [20.0]


def test_parse_output_empty_json_returns_no_metrics():
    out = llama_bench.parse_output("[]", "")
    assert out == {"_backend": {}}


def test_parse_output_ignores_non_list_json():
    # A run that failed but printed an error object rather than a list of tests should not
    # produce phantom metrics.
    assert llama_bench.parse_output('{"error": "boom"}', "") == {}


def test_find_binary_prefers_env_var_over_hint_search(tmp_path, monkeypatch):
    """A caller-supplied path (LLAMA_BENCH_BIN) must win over PATH / hint-directory
    discovery, so a per-run override actually applies.
    """
    fake = tmp_path / "llama-bench.exe"
    fake.write_text("")
    monkeypatch.setenv("LLAMA_BENCH_BIN", str(fake))
    # Even with an explicit hint of "nothing here", the env var must still resolve.
    assert llama_bench.find_binary() == str(fake)


def test_find_binary_returns_none_when_nothing_matches(monkeypatch, tmp_path):
    """A test host without the binary must get a None back, not an exception — the
    suite runner promises to surface a clean error, not a stack trace.
    """
    monkeypatch.delenv("LLAMA_BENCH_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))         # empty PATH
    # Point the hint search at an empty tmp dir too.
    monkeypatch.setattr(llama_bench, "_HINT_DIRS", (tmp_path,))
    assert llama_bench.find_binary() is None


def test_run_native_returns_error_when_binary_missing(monkeypatch, tmp_path):
    """suites.run_gen(engine="native") must not raise on a fresh box without the release
    zip — a missing binary is a configuration state, not a bug. The record should carry
    an `_error` string so the day's log can print it verbatim.
    """
    monkeypatch.delenv("LLAMA_BENCH_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(llama_bench, "_HINT_DIRS", (tmp_path,))
    res = llama_bench.run_native("nonexistent.gguf")
    assert "_error" in res
    assert "llama-bench" in res["_error"].lower()


def test_run_native_reports_missing_model_before_launching(monkeypatch, tmp_path):
    """If the binary exists but the GGUF does not, fail early with a readable message
    rather than a subprocess exit code the caller has to decode.
    """
    fake = tmp_path / "llama-bench.exe"
    fake.write_text("")
    monkeypatch.setenv("LLAMA_BENCH_BIN", str(fake))
    res = llama_bench.run_native("does-not-exist.gguf")
    assert "_error" in res
    assert "model" in res["_error"].lower()


def test_run_gen_rejects_unknown_engine():
    """A typo in --engine should fail loudly at the suite level, not silently fall through
    to python and mask the intent.
    """
    with pytest.raises(ValueError, match="engine"):
        suites.run_gen("does-not-matter.gguf", engine="cudnn")


def test_config_key_treats_missing_engine_as_python():
    """A baseline pinned before the native backend existed did not record `engine`. It must
    still compare cleanly to a python-engine run today — otherwise adding the field would
    invalidate every historical baseline the moment this ships.
    """
    old = {"config": {"hybrid": False, "model": None, "ctx_tokens": 512, "gen_tokens": 32,
                      "threads": None}}
    new = {"config": {"hybrid": False, "model": None, "ctx_tokens": 512, "gen_tokens": 32,
                      "threads": None, "engine": "python"}}
    assert store.config_key(old) == store.config_key(new)


def test_config_key_separates_python_from_native():
    """python-baseline and native-run must NOT diff as if they were the same measurement:
    a +33 % prefill from switching engines is a toolchain fact, not a code change.
    """
    py = {"config": {"engine": "python", "model": "m.gguf", "hybrid": False,
                     "ctx_tokens": 512, "gen_tokens": 32, "threads": None}}
    nt = {"config": {"engine": "native", "model": "m.gguf", "hybrid": False,
                     "ctx_tokens": 512, "gen_tokens": 32, "threads": None}}
    assert store.config_key(py) != store.config_key(nt)
    diff = store.compare({"fingerprint_key": {}, "config": py["config"], "suites": {}},
                          {"fingerprint_key": {}, "config": nt["config"], "suites": {}})
    assert diff["config_diff"] is not None
    assert diff["config_diff"]["baseline"]["engine"] == "python"
    assert diff["config_diff"]["current"]["engine"] == "native"


def test_cli_engine_flag_is_recorded_in_config():
    """The CLI carries --engine into record.config so the record itself proves which
    engine produced the numbers.
    """
    args = cli.build_parser().parse_args([
        "run", "--suites", "retrieval", "--engine", "native", "--repeats", "1",
        "--no-wait",
    ])
    assert args.engine == "native"


def test_cli_engine_default_is_python_and_rejects_unknown():
    """The default matches the pre-existing behaviour byte-for-byte; a typo in --engine
    fails at argparse time instead of after a subprocess launch.
    """
    args = cli.build_parser().parse_args(["run", "--suites", "retrieval", "--no-wait"])
    assert args.engine == "python"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([
            "run", "--suites", "retrieval", "--engine", "cudnn", "--no-wait"
        ])


class _FakeCompletedProcess:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


def test_warmup_off_flag_picks_no_warmup_when_help_mentions_it(monkeypatch):
    """Mainline llama-bench --help contains "--no-warmup"; the harness must use that
    exact long flag. Filed 2026-08-08: hardcoding it worked for mainline but broke on
    the ik_llama.cpp fork ("invalid parameter for argument: --no-warmup"). The detector
    is the only correct answer that keeps both binaries reachable from one harness.
    """
    monkeypatch.setattr(llama_bench, "_WARMUP_OFF_CACHE", {})
    monkeypatch.setattr(llama_bench.subprocess, "run",
        lambda *a, **k: _FakeCompletedProcess(stdout="--no-warmup   skip warmup runs"))
    assert llama_bench._warmup_off_flag("mainline/llama-bench.exe") == ["--no-warmup"]


def test_warmup_off_flag_picks_dash_w_zero_when_no_warmup_missing(monkeypatch):
    """The ik_llama.cpp fork's --help lists `-w, --warmup <0|1>` but NOT `--no-warmup`.
    The harness must emit `-w 0` for such binaries or every fork run will exit(1) before
    a single token is measured — the exact failure seen on 2026-08-08.
    """
    monkeypatch.setattr(llama_bench, "_WARMUP_OFF_CACHE", {})
    monkeypatch.setattr(llama_bench.subprocess, "run",
        lambda *a, **k: _FakeCompletedProcess(stdout="-w, --warmup <0|1>"))
    assert llama_bench._warmup_off_flag("fork/llama-bench.exe") == ["-w", "0"]


def test_warmup_off_flag_is_cached_per_binary(monkeypatch):
    """`bench sweep` runs the same binary N times over a grid. Re-probing `--help` on every
    cell is wasted work AND makes the sweep sensitive to a --help hiccup partway through
    (a transient failure would silently flip the flag mid-sweep). Cache seals the answer.
    """
    monkeypatch.setattr(llama_bench, "_WARMUP_OFF_CACHE", {})
    calls = {"n": 0}
    def one_shot(*a, **k):
        calls["n"] += 1
        return _FakeCompletedProcess(stdout="--no-warmup")
    monkeypatch.setattr(llama_bench.subprocess, "run", one_shot)
    llama_bench._warmup_off_flag("same/binary")
    llama_bench._warmup_off_flag("same/binary")
    llama_bench._warmup_off_flag("same/binary")
    assert calls["n"] == 1


def test_warmup_off_flag_falls_back_to_dash_w_zero_when_probe_fails(monkeypatch):
    """A --help that times out, permission-denies, or otherwise blows up must not crash the
    whole run_native call. Falling back to `-w 0` keeps the fork reachable (the more likely
    case for a probe failure — mainline binaries have well-behaved --help). If mainline's
    --help failed for some reason, the mainline invocation will surface a clean argparse
    error from the binary itself.
    """
    monkeypatch.setattr(llama_bench, "_WARMUP_OFF_CACHE", {})
    def blow_up(*a, **k):
        raise OSError("simulated probe failure")
    monkeypatch.setattr(llama_bench.subprocess, "run", blow_up)
    assert llama_bench._warmup_off_flag("weird/binary") == ["-w", "0"]


def test_run_native_uses_the_probed_warmup_flag(monkeypatch, tmp_path):
    """End-to-end: the flag chosen by _warmup_off_flag must land in the actual argv the
    harness runs. Guards against a future refactor that re-hardcodes one convention.
    """
    fake_bin = tmp_path / "llama-bench.exe"
    fake_bin.write_text("")
    fake_model = tmp_path / "m.gguf"
    fake_model.write_text("")
    monkeypatch.setenv("LLAMA_BENCH_BIN", str(fake_bin))
    monkeypatch.setattr(llama_bench, "_WARMUP_OFF_CACHE", {str(fake_bin): ("-w", "0")})
    captured = {}
    def fake_run(cmd, **k):
        captured["cmd"] = cmd
        return _FakeCompletedProcess(
            stdout='[{"n_prompt": 512, "n_gen": 0, "samples_ts": [50.0], "avg_ts": 50.0}]',
            stderr="",
        )
    monkeypatch.setattr(llama_bench.subprocess, "run", fake_run)
    llama_bench.run_native(str(fake_model), ctx_tokens=512, gen_tokens=32, repeats=1)
    assert "-w" in captured["cmd"] and "0" in captured["cmd"]
    assert "--no-warmup" not in captured["cmd"]
