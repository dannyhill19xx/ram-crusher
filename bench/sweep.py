"""Engine auto-tuner: search the llama.cpp knob grid and report the measured optimum.

Why a sweep instead of a fixed recipe: on CPU, prefill is arithmetic-bound and decode is
memory-bandwidth-bound, so they do NOT share an optimal thread count or batch shape — and
the optimum moves with cache size, core count and SMT. The project's config currently
hardcodes threads=4 / threads_batch=4 for every deployment (service/config.py), and the
production target (a 4-vCPU Zen4 VM) is a different machine from the dev laptop. A grid
that is measured, per box, replaces a guess that travels badly.

Two guards, both learned from this project's own measurements:

- **Oversubscription is a real cliff, not a mild loss.** spike/threads.py measured matmul
  throughput collapse from ~300 GFLOP/s to 9 GFLOP/s at 16 threads on 8 logical cores. So
  the sweep reports the whole grid, not just the winner: a config that wins by 3% while
  sitting next to a cliff is a bad default.
- **Thermal drift makes ordering unreliable.** The grid is run in a fixed order and each
  cell is best-of-N; the report includes each cell's spread so a "win" that is inside the
  spread of its neighbour can be recognized as noise rather than a finding.
"""
import itertools

from . import suites


def _grid(spec):
    """{"threads": [2,4,8], "n_ubatch": [128,512]} -> [{"threads":2,"n_ubatch":128}, ...]"""
    keys = sorted(spec)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(spec[k] for k in keys))]


def parse_grid(text):
    """"threads=2,4,8 n_ubatch=128,512 kv_type=f16,q8_0" -> {key: [typed values]}"""
    spec = {}
    for token in (text or "").split():
        if "=" not in token:
            raise ValueError(f"grid item {token!r} must look like key=v1,v2")
        key, _, vals = token.partition("=")
        parsed = []
        for v in vals.split(","):
            v = v.strip()
            if not v:
                continue
            try:
                parsed.append(int(v))
            except ValueError:
                parsed.append(v)
        if not parsed:
            raise ValueError(f"grid item {token!r} has no values")
        spec[key.strip()] = parsed
    if not spec:
        raise ValueError("empty grid")
    return spec


def run(model_path, grid_spec, ctx_tokens=512, gen_tokens=32, repeats=2, base=None):
    """Measure every cell. Returns [{"config":..., "metrics":..., "error":...}] in grid order.

    A cell that fails to even load (an unsupported kv_type for this build, a batch shape the
    engine rejects) is recorded with its error and skipped — a partial grid is a result, an
    aborted sweep is not.
    """
    cells = []
    for combo in _grid(grid_spec):
        cfg = dict(base or {})
        cfg.update(combo)
        try:
            metrics = suites.run_gen(model_path, ctx_tokens=ctx_tokens,
                                     gen_tokens=gen_tokens, repeats=repeats, **cfg)
            cells.append({"config": combo, "metrics": metrics, "error": None})
        except Exception as ex:
            cells.append({"config": combo, "metrics": None,
                          "error": f"{type(ex).__name__}: {ex}"})
    return cells


def best(cells, metric="prefill_tps", higher_is_better=True):
    """The winning cell for one metric, or None if every cell failed."""
    scored = [(c["metrics"][metric]["best"], c) for c in cells
              if c["metrics"] and c["metrics"].get(metric)]
    if not scored:
        return None
    return (max if higher_is_better else min)(scored, key=lambda p: p[0])[1]


def format_report(cells):
    lines = [f"{'config':44}{'prefill t/s':>13}{'decode t/s':>12}{'ttft s':>9}   spread(prefill)",
             "-" * 100]
    for c in cells:
        cfg = ",".join(f"{k}={v}" for k, v in sorted(c["config"].items()))
        if c["error"]:
            lines.append(f"{cfg:44}{'FAILED':>13}   {c['error'][:40]}")
            continue
        m = c["metrics"]
        p, d, t = m["prefill_tps"], m["decode_tps"], m["ttft_s"]
        spread = (p["best"] - p["worst"]) / p["best"] * 100 if p["best"] else 0.0
        lines.append(f"{cfg:44}{p['best']:>13.2f}{d['best']:>12.2f}{t['best']:>9.2f}"
                     f"   ±{spread:.1f}%")
    lines.append("-" * 100)
    for metric, hib, label in (("prefill_tps", True, "PREFILL (TTFT)"),
                               ("decode_tps", True, "DECODE (answer speed)")):
        win = best(cells, metric, hib)
        if win:
            cfg = ",".join(f"{k}={v}" for k, v in sorted(win["config"].items()))
            lines.append(f"best {label:22} {cfg}  -> {win['metrics'][metric]['best']:.2f} t/s")
    lines.append("NOTE: prefill and decode optima may differ — llama.cpp takes separate "
                 "-t / -tb, use both winners.")
    return "\n".join(lines)
