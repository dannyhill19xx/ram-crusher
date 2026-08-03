"""Tests for the benchmark harness itself.

The harness is the thing that decides whether a change ships, so its comparison logic
needs to be right in the cases that matter: a quality drop must FAIL even when speed
improved, noise must read as UNCHANGED, and results from a different box/build must not
be silently compared.
"""
from bench import fingerprint, store


def _rec(fp_key, suites, timestamp="20260729T120000Z", config=None):
    return {"timestamp": timestamp, "label": "t", "fingerprint_key": fp_key,
            "config": config if config is not None else {"hybrid": False, "model": None,
                                                         "ctx_tokens": 512, "gen_tokens": 32,
                                                         "threads": None},
            "suites": suites}


def _s(*vals, higher_is_better=True):
    return store.summarize(list(vals), higher_is_better=higher_is_better)


KEY = {"cpu": "x86", "cores_physical": 4, "simd": {"AVX2": True}}


def test_summarize_uses_best_and_records_spread():
    s = store.summarize([10.0, 12.0, 11.0], higher_is_better=True)
    assert s["best"] == 12.0            # best-of-N is the comparator (least interference)
    assert s["median"] == 11.0
    assert s["worst"] == 10.0
    assert s["n"] == 3 and s["samples"] == [10.0, 12.0, 11.0]


def test_summarize_lower_is_better_flips_best():
    s = store.summarize([1.0, 0.5, 0.8], higher_is_better=False)
    assert s["best"] == 0.5 and s["worst"] == 1.0


def test_summarize_empty_is_none():
    assert store.summarize([]) is None
    assert store.summarize([None, None]) is None


def test_speed_improvement_is_reported():
    base = _rec(KEY, {"gen": {"decode_tps": _s(10.0)}})
    cur = _rec(KEY, {"gen": {"decode_tps": _s(15.0)}})
    diff = store.compare(base, cur)
    assert diff["verdict"] == "IMPROVED"
    row = diff["rows"][0]
    assert row["status"] == "improved" and row["delta_pct"] == 50.0


def test_noise_inside_tolerance_is_unchanged():
    base = _rec(KEY, {"gen": {"decode_tps": _s(10.0)}})
    cur = _rec(KEY, {"gen": {"decode_tps": _s(10.3)}})       # +3%, inside the 5% band
    assert store.compare(base, cur)["verdict"] == "UNCHANGED"


def test_lower_is_better_metric_direction_is_respected():
    base = _rec(KEY, {"e2e": {"ttft_s": _s(10.0, higher_is_better=False)}})
    faster = _rec(KEY, {"e2e": {"ttft_s": _s(5.0, higher_is_better=False)}})
    diff = store.compare(base, faster)
    assert diff["verdict"] == "IMPROVED"          # halving TTFT is a WIN, not a regression
    assert diff["rows"][0]["delta_pct"] == -50.0  # raw delta stays signed/honest
    assert diff["rows"][0]["direction"] == "lower"


def test_quality_gate_regression_fails_even_when_speed_improves():
    base = _rec(KEY, {"retrieval": {"recall_at_3": _s(1.0)}, "gen": {"decode_tps": _s(10.0)}})
    cur = _rec(KEY, {"retrieval": {"recall_at_3": _s(0.7)}, "gen": {"decode_tps": _s(30.0)}})
    diff = store.compare(base, cur)
    assert diff["verdict"] == "FAILED"            # 3x speed does NOT buy a recall drop
    gate_row = next(r for r in diff["rows"] if r["metric"].endswith("recall_at_3"))
    assert gate_row["gate"] is True and gate_row["status"] == "regressed"


def test_speed_only_regression_is_regressed_not_failed():
    base = _rec(KEY, {"gen": {"decode_tps": _s(10.0)}})
    cur = _rec(KEY, {"gen": {"decode_tps": _s(7.0)}})
    assert store.compare(base, cur)["verdict"] == "REGRESSED"


def test_fingerprint_mismatch_marks_incomparable():
    other = dict(KEY, simd={"AVX2": True, "AVX512": True})
    diff = store.compare(_rec(KEY, {"gen": {"decode_tps": _s(10.0)}}),
                         _rec(other, {"gen": {"decode_tps": _s(20.0)}}))
    assert diff["comparable"] is False
    assert diff["fingerprint_diff"]["current"]["simd"]["AVX512"] is True
    assert "NOT comparable" in store.format_report(diff)


def test_new_and_missing_metrics_do_not_crash_or_gate():
    base = _rec(KEY, {"gen": {"decode_tps": _s(10.0)}})
    cur = _rec(KEY, {"gen": {"prefill_tps": _s(40.0)}})
    diff = store.compare(base, cur)
    statuses = {r["metric"]: r["status"] for r in diff["rows"]}
    assert statuses["gen.decode_tps"] == "missing"
    assert statuses["gen.prefill_tps"] == "new"
    assert diff["verdict"] == "UNCHANGED"          # appearing/disappearing != regressing


def test_zero_baseline_does_not_divide_by_zero():
    base = _rec(KEY, {"gen": {"decode_tps": _s(0.0)}})
    cur = _rec(KEY, {"gen": {"decode_tps": _s(5.0)}})
    assert store.compare(base, cur)["rows"][0]["delta_pct"] == float("inf")


def test_unknown_metric_defaults_to_speed_higher_is_better():
    meta = store.meta_for("some_new_throughput")
    assert meta == {"higher_is_better": True, "gate": False, "floor": 0.0}


# ------------------------------------------------------------------ magnitude floor

def test_sub_millisecond_jitter_is_negligible_not_a_regression():
    """The defect this fixes: the first real run reported retrieve_ms 0.147 -> 0.480 as a
    '+227% regression' — a third of a millisecond, beside a multi-second TTFT."""
    base = _rec(KEY, {"retrieval": {"retrieve_ms": _s(0.147, higher_is_better=False)}})
    cur = _rec(KEY, {"retrieval": {"retrieve_ms": _s(0.480, higher_is_better=False)}})
    diff = store.compare(base, cur)
    assert diff["rows"][0]["status"] == "negligible"
    assert diff["verdict"] == "UNCHANGED"
    assert "negligible" in store.format_report(diff)


def test_crossing_the_floor_is_judged_normally():
    """Only when BOTH sides are tiny is the metric ignored; a real slowdown into the visible
    range must still register."""
    base = _rec(KEY, {"retrieval": {"retrieve_ms": _s(5.0, higher_is_better=False)}})
    cur = _rec(KEY, {"retrieval": {"retrieve_ms": _s(400.0, higher_is_better=False)}})
    assert store.compare(base, cur)["rows"][0]["status"] == "regressed"


def test_quality_metrics_have_no_floor():
    """A recall drop matters at any absolute value, so it can never be 'negligible'."""
    base = _rec(KEY, {"retrieval": {"recall_at_3": _s(0.02)}})
    cur = _rec(KEY, {"retrieval": {"recall_at_3": _s(0.01)}})
    diff = store.compare(base, cur)
    assert diff["rows"][0]["status"] == "regressed"
    assert diff["verdict"] == "FAILED"


def test_throughput_has_no_floor():
    base = _rec(KEY, {"gen": {"decode_tps": _s(0.4)}})
    cur = _rec(KEY, {"gen": {"decode_tps": _s(0.2)}})
    assert store.compare(base, cur)["rows"][0]["status"] == "regressed"


# ------------------------------------------------------------------ config comparability

def test_different_run_config_marks_incomparable():
    """BM25-only vs hybrid retrieval differ by ~33x in latency by DESIGN; diffing them as if
    they measured the same thing reports a catastrophe that isn't one."""
    bm25 = _rec(KEY, {"retrieval": {"retrieve_ms": _s(0.15, higher_is_better=False)}},
                config={"hybrid": False, "model": None, "ctx_tokens": 512,
                        "gen_tokens": 32, "threads": None})
    hybrid = _rec(KEY, {"retrieval": {"retrieve_ms": _s(4.92, higher_is_better=False)}},
                  config={"hybrid": True, "model": None, "ctx_tokens": 512,
                          "gen_tokens": 32, "threads": None})
    diff = store.compare(bm25, hybrid)
    assert diff["comparable"] is False
    assert diff["config_diff"]["current"]["hybrid"] is True
    assert diff["fingerprint_diff"] is None            # the HARDWARE matched; the config didn't
    assert "CONFIG MISMATCH" in store.format_report(diff)


def test_same_config_is_comparable():
    base = _rec(KEY, {"gen": {"decode_tps": _s(10.0)}})
    cur = _rec(KEY, {"gen": {"decode_tps": _s(11.0)}})
    assert store.compare(base, cur)["comparable"] is True


def test_a_different_model_is_not_a_speedup():
    base = _rec(KEY, {"gen": {"decode_tps": _s(6.0)}},
                config={"hybrid": False, "model": "7b.gguf", "ctx_tokens": 512,
                        "gen_tokens": 32, "threads": 4})
    cur = _rec(KEY, {"gen": {"decode_tps": _s(20.0)}},
               config={"hybrid": False, "model": "0.5b.gguf", "ctx_tokens": 512,
                       "gen_tokens": 32, "threads": 4})
    diff = store.compare(base, cur)
    assert diff["comparable"] is False and diff["config_diff"] is not None


def test_config_key_tolerates_a_record_without_config():
    # `engine` is deliberately not None -- see store.config_key: a record predating the
    # native backend implicitly ran the only engine that existed, so it must compare cleanly
    # to a modern engine="python" record instead of reading as incomparable.
    expected = {k: None for k in store.COMPARABLE_CONFIG_KEYS} | {"engine": "python"}
    assert store.config_key({}) == expected
    assert store.config_key(None) == expected


def test_comparable_key_excludes_commit_and_packages():
    fp = {"cpu": "x86", "cores_physical": 4, "simd": {"AVX2": True},
          "git_commit": "abc1234", "packages": {"numpy": "1.0"}}
    key = fingerprint.comparable_key(fp)
    assert key == {"cpu": "x86", "cores_physical": 4, "simd": {"AVX2": True}}


def test_format_report_lists_every_metric_and_verdict():
    base = _rec(KEY, {"retrieval": {"recall_at_3": _s(1.0), "retrieve_ms": _s(5.0)}})
    cur = _rec(KEY, {"retrieval": {"recall_at_3": _s(1.0), "retrieve_ms": _s(2.0)}})
    text = store.format_report(store.compare(base, cur))
    assert "retrieval.recall_at_3" in text and "retrieval.retrieve_ms" in text
    assert "VERDICT:" in text and "[GATE]" in text
