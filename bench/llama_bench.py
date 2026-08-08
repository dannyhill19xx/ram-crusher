"""Native `llama-bench` subprocess backend for `bench.suites.run_gen`.

Reaches the release binary that llama-cpp-python cannot: the Windows pip wheel is AVX2-only
and has no ``--load-mode``, so ``bench sweep`` and ``bench run --suites gen`` measure the
AVX2 build regardless of what the CPU actually supports. Filed 2026-07-30 as backlog #9;
the +33 % prefill from 2026-07-29 (`docs/optimization/2026-07-29-avx512-and-budget.md`) was
measured by hand because the harness could not reach the icelake-dispatched CPU DLL.

This module wraps ``llama-bench`` from the official release zip via ``subprocess``, parses
its ``-o json`` output, and returns the same metric shape as ``suites.run_gen`` so a native
run and a python-backend run land side-by-side in one record and diff cleanly. The binary
is discovered via ``$LLAMA_BENCH_BIN``, then PATH, then a small list of well-known
Windows install locations produced by unpacking the release zip.

Two conscious edges:

- **JSON is the only supported output.** ``-o md`` looks nicer to a human, but the daily
  loop reads the record programmatically, and a table-scraping parser rots every time
  llama.cpp reflows a column. JSON has been the same shape for the whole run of releases
  this project has used, and llama.cpp treats it as a stable output.
- **We record what ``llama-bench`` decided to load, not what we told it.** ``stderr`` of
  the run carries ``load_backend: loaded CPU backend from …ggml-cpu-icelake.dll``, and
  ``ggml-cpu-icelake.dll`` versus ``ggml-cpu-avx2.dll`` is exactly the thing this backend
  exists to make visible. Surfaced as ``_backend.cpu_dll`` alongside the metrics.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import store

_ENV_VAR = "LLAMA_BENCH_BIN"

# Where the release zip is typically unpacked on this project's boxes. Kept short on purpose:
# users who need something exotic set ``LLAMA_BENCH_BIN`` explicitly. The `b*` glob catches
# whatever build number happens to be installed without hard-coding the current one.
_HINT_DIRS = (
    Path.home() / "lcbin",
)
_HINT_NAMES = ("llama-bench.exe", "llama-bench")

# Warmup-flag conventions differ between binaries this project uses:
#   - Mainline llama.cpp (~/lcbin/b*) accepts ``--no-warmup``; ``-w`` is unknown.
#   - The ik_llama.cpp fork (`/d/ik_llama/build/bin/llama-bench.exe`, the +5.8x prefill
#     build adopted 2026-08-07) accepts ``-w 0`` / ``--warmup 0``; ``--no-warmup`` errors
#     with "invalid parameter for argument: --no-warmup".
# One flag string cannot cover both, so the harness probes each binary's ``--help`` once
# and picks the compatible spelling. Filed 2026-08-08 after the harness's hardcoded
# ``--no-warmup`` blocked measuring the very fork whose adoption it was supposed to record.
_WARMUP_OFF_CACHE = {}


def find_binary(hint=None):
    """Locate a ``llama-bench`` binary, or return None.

    Search order, first hit wins:

    1. ``hint`` (a caller-provided absolute path or command name).
    2. ``$LLAMA_BENCH_BIN``.
    3. ``shutil.which("llama-bench")`` / ``.exe``.
    4. Any ``llama-bench(.exe)`` under a hint directory (``~/lcbin``), including one level
       of ``b<build>`` subdirectory. The most recently modified match wins so an upgrade to
       a newer build is picked up without config changes.
    """
    for c in _direct_candidates(hint):
        p = Path(c)
        if p.is_file():
            return str(p)
        which = shutil.which(c)
        if which:
            return which
    for name in _HINT_NAMES:
        which = shutil.which(name)
        if which:
            return which
    hits = []
    for d in _HINT_DIRS:
        if not d.is_dir():
            continue
        for name in _HINT_NAMES:
            for p in [d / name, *d.glob(f"*/{name}")]:
                if p.is_file():
                    hits.append(p)
    if hits:
        return str(max(hits, key=lambda p: p.stat().st_mtime))
    return None


def _direct_candidates(hint):
    out = []
    if hint:
        out.append(hint)
    envp = os.environ.get(_ENV_VAR)
    if envp:
        out.append(envp)
    return out


def _warmup_off_flag(bin_path):
    """Return the flag arg list that disables warmup on ``bin_path``.

    Mainline uses ``--no-warmup``; the ik_llama.cpp fork uses ``-w 0``. Detected once by
    scraping ``--help`` for the mainline long form; the answer is cached per binary path
    so a `bench sweep` doesn't invoke ``--help`` on every cell.
    """
    key = str(bin_path)
    cached = _WARMUP_OFF_CACHE.get(key)
    if cached is not None:
        return list(cached)
    try:
        # ``--help`` on both binaries prints to stdout on some builds and stderr on others;
        # combine and search once. 10s is generous — this call is a cheap ``--help`` dump.
        proc = subprocess.run([str(bin_path), "--help"], capture_output=True, text=True,
                              timeout=10)
        text = (proc.stdout or "") + (proc.stderr or "")
    except Exception:
        # Probe failure -> assume mainline flag; run_native will surface the real error
        # from the actual invocation, not from a --help hiccup on an exotic binary.
        text = ""
    if "--no-warmup" in text:
        flag = ["--no-warmup"]
    else:
        # Fork accepts ``-w 0``. If neither form is documented, we still prefer ``-w 0``
        # because a bogus flag is caught by the binary's argparse-equivalent, which yields
        # a clean RuntimeError from run_native, not a silent misconfiguration.
        flag = ["-w", "0"]
    _WARMUP_OFF_CACHE[key] = tuple(flag)
    return list(flag)


def _pack_tests(tests):
    """Aggregate ``llama-bench``'s JSON test list into prefill / decode metric summaries.

    ``llama-bench`` emits one JSON object per test shape, carrying ``avg_ts`` (mean t/s over
    ``-r`` repeats), ``stddev_ts`` and the raw ``samples_ts``. We treat each repeat as a
    sample in ``store.summarize`` so best/median/worst come out of the real distribution
    rather than a mean-of-mean, which is what the rest of the harness uses.

    Shapes recognised:

    - ``n_prompt > 0, n_gen == 0`` -> prefill test (`-p N`). Samples land in ``prefill_tps``.
    - ``n_prompt == 0, n_gen > 0`` -> decode test on an empty KV (`-n N`). Samples land in
      ``decode_tps``. This is what ``bench.suites.run_gen`` also measures, so the numbers
      are directly comparable.
    - ``n_prompt > 0 and n_gen > 0`` -> ``-pg`` paired test (prefill-then-decode reported as
      one combined t/s). Not directly comparable to either axis, so surfaced verbatim under
      ``pg_tests`` for callers that opted into ``-pg`` via ``extra_args``.
    """
    prefill, decode, pg = [], [], []
    for t in tests:
        np_, ng = int(t.get("n_prompt") or 0), int(t.get("n_gen") or 0)
        samples = [float(s) for s in (t.get("samples_ts") or []) if s is not None]
        if not samples and t.get("avg_ts") is not None:
            samples = [float(t["avg_ts"])]
        if np_ > 0 and ng == 0:
            prefill.extend(samples)
        elif np_ == 0 and ng > 0:
            decode.extend(samples)
        elif np_ > 0 and ng > 0:
            pg.append(t)
    out = {}
    if prefill:
        out["prefill_tps"] = store.summarize(prefill, higher_is_better=True)
    if decode:
        out["decode_tps"] = store.summarize(decode, higher_is_better=True)
    if pg:
        out["pg_tests"] = pg
    return out


# Test-carried fields worth remembering: the ones that identify WHICH binary produced the
# numbers, and the config knobs llama-bench actually applied (defaults may not match ours).
_BACKEND_FIELDS = ("build_number", "build_commit", "backends", "cpu_info", "model_type",
                   "model_size", "model_n_params", "n_threads", "n_batch", "n_ubatch",
                   "load_mode", "flash_attn", "type_k", "type_v")


def _backend_info(tests, stderr):
    """Everything that identifies WHICH binary produced these numbers.

    The first test in the JSON carries build_number / build_commit / n_threads etc. ``stderr``
    carries the ``load_backend: loaded CPU backend from …ggml-cpu-icelake.dll`` line that
    llama.cpp prints during startup — this is exactly the thing the native backend exists to
    make measurable, so it is not enough to log it; we lift it into the record.
    """
    info = {}
    if tests:
        for k in _BACKEND_FIELDS:
            v = tests[0].get(k)
            if v is not None:
                info[k] = v
    for line in (stderr or "").splitlines():
        low = line.lower()
        if "loaded cpu backend from" in low:
            # "load_backend: loaded CPU backend from C:\...\ggml-cpu-icelake.dll"
            info["cpu_dll"] = line.rsplit(" ", 1)[-1].strip()
            break
    return info


def run_native(model_path, ctx_tokens=512, gen_tokens=32, threads=None, repeats=3,
               binary=None, timeout_s=1800, extra_args=()):
    """Run ``llama-bench`` as a subprocess and return the same metrics shape as ``run_gen``.

    Returns ``{"prefill_tps": summary, "decode_tps": summary, "_backend": {...}, "_cmd": [...]}``
    on success. On binary-not-found returns ``{"_error": "…"}`` so a suite runner can decide
    to skip cleanly without a subprocess traceback. On non-zero exit or invalid JSON, raises
    ``RuntimeError`` with the stderr tail so the caller sees WHY.

    ``extra_args`` is passed verbatim to the binary, so a caller who wants ``-fa on`` or
    ``-ctk q8_0`` gets it without a wrapper knob per flag — the whole point of the native
    backend is to reach flags the python wrapper does not expose.
    """
    bin_ = find_binary(binary)
    if not bin_:
        return {"_error": f"llama-bench binary not found (set ${_ENV_VAR}, install the "
                          f"official release zip, or add llama-bench to PATH)."}
    if not Path(model_path).is_file():
        return {"_error": f"model file not found: {model_path}"}
    cmd = [bin_, "-m", str(model_path), "-p", str(int(ctx_tokens)),
           "-n", str(int(gen_tokens)), "-r", str(int(repeats)),
           *_warmup_off_flag(bin_), "-o", "json"]
    if threads is not None:
        cmd.extend(["-t", str(int(threads))])
    for arg in extra_args:
        cmd.append(str(arg))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as ex:
        raise RuntimeError(f"llama-bench timed out after {timeout_s}s: {ex}") from ex
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-5:])
        raise RuntimeError(f"llama-bench exit {proc.returncode}:\n{tail}")
    try:
        tests = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError as ex:
        head = (proc.stdout or "")[:300]
        raise RuntimeError(f"llama-bench produced non-JSON output ({ex}). "
                           f"stdout head: {head!r}") from ex
    if not isinstance(tests, list) or not tests:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-5:])
        raise RuntimeError(f"llama-bench returned an empty result list.\nstderr tail: {tail}")
    out = _pack_tests(tests)
    out["_backend"] = _backend_info(tests, proc.stderr)
    out["_cmd"] = cmd
    return out


def parse_output(stdout, stderr=""):
    """Parse-only entry point for unit tests. Same output shape as ``run_native`` minus ``_cmd``.

    Kept public so a test can feed captured JSON and stderr without a real subprocess call —
    otherwise the parser would only ever be exercised on machines with the release binary
    installed, and a shape change in llama.cpp would break the daily loop silently.
    """
    tests = json.loads(stdout or "[]")
    if not isinstance(tests, list):
        return {}
    out = _pack_tests(tests)
    out["_backend"] = _backend_info(tests, stderr)
    return out


def main(argv=None):
    """Standalone entry: ``python -m bench.llama_bench --model … [--ctx …] [--gen …]``.

    Not the primary interface — ``python -m bench run --suites gen --engine native`` is —
    but useful for a smoke check without going through the whole suites machinery.
    """
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bench.llama_bench")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--binary", default=None)
    ap.add_argument("--extra", nargs="*", default=[])
    args = ap.parse_args(argv)
    res = run_native(args.model, ctx_tokens=args.ctx, gen_tokens=args.gen,
                     threads=args.threads, repeats=args.repeats, binary=args.binary,
                     extra_args=args.extra)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if "_error" not in res else 3


if __name__ == "__main__":
    sys.exit(main())
