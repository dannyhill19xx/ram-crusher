"""Result records: persist, pin a baseline, and diff with noise- and direction-awareness.

Three design choices that come straight from measuring on a cheap laptop:

1. **min-of-N, not mean-of-N, for speed.** A thermally-throttled 4-core laptop produces a
   long right tail (background work, turbo decay). The mean tracks the interference; the
   MINIMUM latency / MAXIMUM throughput sample tracks the machine. Both are recorded; the
   min/max is what `compare` judges.
2. **A tolerance band.** Anything inside it is "no change", not a win. Reporting a 2%
   improvement on this hardware is reporting noise.
3. **Quality metrics are gates, not scores.** A speed change that drops recall@3 is a
   regression even if it doubles throughput — "fastest AND best" is one gate, not two
   competing numbers. `compare` marks a run FAILED when any `higher_is_better` quality
   metric drops beyond tolerance, regardless of speed.
"""
import json
import os
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
BASELINE_FILE = RESULTS_DIR / "baseline.json"

# Metric direction, which are quality gates rather than speed measurements, and a MAGNITUDE
# FLOOR below which a metric is too small to matter on this product's time scale.
#
# The floor is not cosmetic. The first real run of this harness flagged
# `retrieve_ms 0.147 -> 0.480` as a "+227% regression" — a third of a millisecond of jitter,
# sitting next to a multi-second TTFT. A gate that fires on that is noise, and a noisy gate gets
# ignored, which defeats the whole harness. When BOTH sides of a comparison are under the floor,
# the metric reports `negligible` and cannot regress a run.
#
# A metric absent from here still gets compared, defaulting to higher-is-better/speed/no floor.
METRIC_META = {
    "prefill_tps":      {"higher_is_better": True,  "gate": False, "floor": 0.0},
    "decode_tps":       {"higher_is_better": True,  "gate": False, "floor": 0.0},
    # 50 ms: below this, latency is invisible next to a >1 s prefill.
    "ttft_s":           {"higher_is_better": False, "gate": False, "floor": 0.05},
    "answer_s":         {"higher_is_better": False, "gate": False, "floor": 0.1},
    "peak_rss_mb":      {"higher_is_better": False, "gate": False, "floor": 16.0},
    # 1 s: indexing happens off the request path; a few ms there changes nothing.
    "index_s":          {"higher_is_better": False, "gate": False, "floor": 1.0},
    # 10 ms: retrieval is ~0.5% of a 2 s answer at that point.
    "retrieve_ms":      {"higher_is_better": False, "gate": False, "floor": 10.0},
    # Quality has NO floor: a recall drop matters at any absolute value.
    "recall_at_3":      {"higher_is_better": True,  "gate": True,  "floor": 0.0},
    "mrr":              {"higher_is_better": True,  "gate": True,  "floor": 0.0},
    # Generation quality (bench/answers.py). Also gates: swapping the model is the biggest CPU
    # speed lever, and retrieval metrics are model-independent, so without these a model change
    # could trade away correctness or drift out of Russian and the harness would call it a win.
    "answer_accuracy":  {"higher_is_better": True,  "gate": True,  "floor": 0.0},
    "ru_ratio":         {"higher_is_better": True,  "gate": True,  "floor": 0.0},
    "false_abstain_rate": {"higher_is_better": False, "gate": True, "floor": 0.0},
    "forbidden_rate":   {"higher_is_better": False, "gate": True,  "floor": 0.0},
    "tokens_per_word":  {"higher_is_better": False, "gate": False, "floor": 0.0},
}

DEFAULT_TOLERANCE = 0.05      # 5% band: below this on a cheap laptop it is noise

# Run-configuration keys that change WHAT is measured, not just how fast it is. Two records
# that differ here are not comparable: a BM25-only retrieval run and a hybrid BM25+dense run
# legitimately differ by 33x in latency and 0.1 in recall, and diffing them reports a
# catastrophe where there is only a different configuration.
COMPARABLE_CONFIG_KEYS = ("hybrid", "model", "ctx_tokens", "gen_tokens", "threads", "engine")


def meta_for(metric):
    return METRIC_META.get(metric, {"higher_is_better": True, "gate": False, "floor": 0.0})


def config_key(record):
    """The run-configuration subset that must match for two records to be comparable.

    `engine` defaults to "python" on records that predate the native backend: the pinned
    baseline was recorded when there was only one engine, and treating a missing key as
    NOT-EQUAL to "python" would mark every past baseline as incomparable the day the
    field was added.
    """
    cfg = (record or {}).get("config") or {}
    out = {k: cfg.get(k) for k in COMPARABLE_CONFIG_KEYS}
    if out.get("engine") is None:
        out["engine"] = "python"
    return out


def summarize(samples, higher_is_better=True):
    """Collapse repeat samples into a comparable point estimate + honest spread."""
    vals = [float(v) for v in samples if v is not None]
    if not vals:
        return None
    vals_sorted = sorted(vals)
    n = len(vals_sorted)
    median = (vals_sorted[n // 2] if n % 2 else
              0.5 * (vals_sorted[n // 2 - 1] + vals_sorted[n // 2]))
    best = max(vals) if higher_is_better else min(vals)
    return {"best": best, "median": median, "worst": min(vals) if higher_is_better else max(vals),
            "n": n, "samples": vals}


def save(record, label=None):
    """Write a run record; returns the path. Filenames are label-scoped and content-keyed
    by the timestamp the CALLER put in the record (the harness never reads the clock
    itself, so a run is reproducible from its inputs)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = str(record.get("timestamp", "unstamped")).replace(":", "").replace(" ", "_")
    name = f"{stamp}-{label or record.get('label', 'run')}.json"
    path = RESULTS_DIR / name
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pin_baseline(record):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_FILE.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return BASELINE_FILE


def load_baseline():
    if not BASELINE_FILE.exists():
        return None
    return load(BASELINE_FILE)


def list_runs():
    if not RESULTS_DIR.exists():
        return []
    return sorted(p for p in RESULTS_DIR.glob("*.json") if p.name != "baseline.json")


def _flatten(record):
    """{suite: {metric: summary}} -> {"suite.metric": summary}, skipping non-metric keys."""
    out = {}
    for suite, metrics in (record.get("suites") or {}).items():
        if not isinstance(metrics, dict):
            continue
        for metric, summary in metrics.items():
            if isinstance(summary, dict) and "best" in summary:
                out[f"{suite}.{metric}"] = summary
    return out


def compare(baseline, current, tolerance=DEFAULT_TOLERANCE):
    """Diff two records.

    Returns {"comparable", "fingerprint_diff", "rows", "verdict"} where each row is
    {metric, baseline, current, delta_pct, direction, gate, status} and status is one of
    "improved" / "regressed" / "unchanged" / "new" / "missing".

    `verdict` is "FAILED" if any gate metric regressed (quality must not be traded for
    speed), "REGRESSED" if only non-gate speed metrics fell, "IMPROVED" if anything rose
    and nothing fell, else "UNCHANGED".
    """
    b_key = (baseline or {}).get("fingerprint_key")
    c_key = (current or {}).get("fingerprint_key")
    b_cfg, c_cfg = config_key(baseline), config_key(current)
    comparable = (b_key == c_key) and (b_cfg == c_cfg)
    b_flat, c_flat = _flatten(baseline or {}), _flatten(current or {})

    rows = []
    for metric in sorted(set(b_flat) | set(c_flat)):
        m = meta_for(metric.split(".", 1)[-1])
        hib = m["higher_is_better"]
        b_sum, c_sum = b_flat.get(metric), c_flat.get(metric)
        if b_sum is None:
            rows.append({"metric": metric, "baseline": None, "current": c_sum["best"],
                         "delta_pct": None, "direction": "higher" if hib else "lower",
                         "gate": m["gate"], "status": "new"})
            continue
        if c_sum is None:
            rows.append({"metric": metric, "baseline": b_sum["best"], "current": None,
                         "delta_pct": None, "direction": "higher" if hib else "lower",
                         "gate": m["gate"], "status": "missing"})
            continue
        b_val, c_val = b_sum["best"], c_sum["best"]
        if b_val == 0:
            delta = 0.0 if c_val == 0 else float("inf")
        else:
            delta = (c_val - b_val) / abs(b_val)
        signed = delta if hib else -delta       # >0 always means "better"
        floor = m.get("floor", 0.0)
        if floor and abs(b_val) < floor and abs(c_val) < floor:
            # Both sides are too small to affect anything the user experiences.
            status = "negligible"
        else:
            status = ("improved" if signed > tolerance else
                      "regressed" if signed < -tolerance else "unchanged")
        rows.append({"metric": metric, "baseline": b_val, "current": c_val,
                     "delta_pct": round(delta * 100, 2),
                     "direction": "higher" if hib else "lower",
                     "gate": m["gate"], "status": status})

    gate_regressed = any(r["gate"] and r["status"] == "regressed" for r in rows)
    any_regressed = any(r["status"] == "regressed" for r in rows)
    any_improved = any(r["status"] == "improved" for r in rows)
    verdict = ("FAILED" if gate_regressed else
               "REGRESSED" if any_regressed else
               "IMPROVED" if any_improved else "UNCHANGED")
    diff = {"comparable": comparable, "rows": rows, "verdict": verdict, "tolerance": tolerance,
            "fingerprint_diff": None, "config_diff": None}
    if b_key != c_key:
        diff["fingerprint_diff"] = {"baseline": b_key, "current": c_key}
    if b_cfg != c_cfg:
        diff["config_diff"] = {"baseline": b_cfg, "current": c_cfg}
    return diff


def format_report(diff):
    """Human-readable table. Kept here so the CLI and the daily scout print identically."""
    lines = []
    if diff.get("fingerprint_diff"):
        lines.append("!! FINGERPRINT MISMATCH — numbers are NOT comparable across these boxes/builds:")
        lines.append(f"   baseline: {json.dumps(diff['fingerprint_diff']['baseline'], sort_keys=True)}")
        lines.append(f"   current:  {json.dumps(diff['fingerprint_diff']['current'], sort_keys=True)}")
        lines.append("")
    if diff.get("config_diff"):
        lines.append("!! CONFIG MISMATCH — these runs measured DIFFERENT things, not the same "
                     "thing at different speeds:")
        lines.append(f"   baseline: {json.dumps(diff['config_diff']['baseline'], sort_keys=True)}")
        lines.append(f"   current:  {json.dumps(diff['config_diff']['current'], sort_keys=True)}")
        lines.append("")
    lines.append(f"{'metric':38}{'baseline':>13}{'current':>13}{'delta':>10}  status")
    lines.append("-" * 86)
    for r in diff["rows"]:
        b = "-" if r["baseline"] is None else f"{r['baseline']:.4g}"
        c = "-" if r["current"] is None else f"{r['current']:.4g}"
        d = "-" if r["delta_pct"] is None else f"{r['delta_pct']:+.1f}%"
        tag = r["status"] + (" [GATE]" if r["gate"] else "")
        lines.append(f"{r['metric']:38}{b:>13}{c:>13}{d:>10}  {tag}")
    lines.append("-" * 86)
    if any(r["status"] == "negligible" for r in diff["rows"]):
        lines.append("negligible = both sides below the metric's magnitude floor "
                     "(too small to affect the user; cannot regress a run)")
    lines.append(f"VERDICT: {diff['verdict']}  (tolerance ±{diff['tolerance']*100:.0f}%, "
                 f"comparator = best-of-N)")
    return "\n".join(lines)
