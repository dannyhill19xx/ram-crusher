"""Benchmark CLI — one command per verb, so the daily loop and a human run the same code.

    python -m bench run --suites retrieval                    # cheap gate, no model
    python -m bench run --suites retrieval,gen --model models/qwen2.5-3b-instruct-q4_k_m.gguf
    python -m bench run --suites retrieval --pin              # pin this record as the baseline
    python -m bench compare                                   # last run vs pinned baseline
    python -m bench list

Exit codes are meaningful so an automated loop can gate on them:
  0 = IMPROVED / UNCHANGED, 1 = REGRESSED (speed only), 2 = FAILED (a quality gate fell),
  3 = usage/collection error.
"""
import argparse
import datetime
import json
import sys
import traceback

from . import fingerprint, guard, store, suites, sweep

_EXIT = {"IMPROVED": 0, "UNCHANGED": 0, "REGRESSED": 1, "FAILED": 2}


def _now_iso():
    # The harness records the clock ONCE, here, and threads it through: suites never read
    # the clock for identity, only for durations. Keeps a record reproducible from inputs.
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _collect(args):
    wanted = [s.strip() for s in args.suites.split(",") if s.strip()]
    need_runtime = any(s in ("gen", "e2e", "answers") for s in wanted)
    fp = fingerprint.collect(with_runtime=True)
    record = {
        "timestamp": _now_iso(),
        "label": args.label or "-".join(wanted),
        "fingerprint": fp,
        "fingerprint_key": fingerprint.comparable_key(fp),
        "config": {"repeats": args.repeats, "model": args.model, "threads": args.threads,
                   "ctx_tokens": args.ctx_tokens, "gen_tokens": args.gen_tokens,
                   "hybrid": args.hybrid, "engine": args.engine},
        "suites": {},
        "errors": {},
    }
    if need_runtime and not args.model:
        print("error: --model is required for the 'gen'/'e2e' suites", file=sys.stderr)
        return None

    unknown = [s for s in wanted if s not in ("retrieval", "tokenizer", "gen", "e2e", "answers")]
    if unknown:
        print(f"error: unknown suite(s): {', '.join(unknown)}", file=sys.stderr)
        return None

    if not args.no_wait:
        record["quiet_wait"] = guard.wait_for_quiet(quiet_pct=args.quiet_pct)
    witness = guard.LoadWitness(quiet_pct=args.quiet_pct)
    with witness:
        _run_suites(record, wanted, args)
    record["load"] = witness.report()
    if record["load"].get("contaminated"):
        print(f"[bench] !! CONTAMINATED: external CPU load peaked at "
              f"{record['load']['external_cpu_pct_peak']}% during the run — these numbers "
              f"understate the box; re-run on an idle machine before gating on them",
              file=sys.stderr)
    return record


def _run_suites(record, wanted, args):
    for name in wanted:
        try:
            if name == "retrieval":
                record["suites"][name] = suites.run_retrieval(repeats=args.repeats,
                                                              hybrid=args.hybrid)
            elif name == "tokenizer":
                for model_id in (args.tokenizers or "Qwen/Qwen2.5-7B-Instruct").split(","):
                    key = "tokenizer:" + model_id.strip().split("/")[-1]
                    record["suites"][key] = suites.run_tokenizer(model_id.strip())
            elif name == "gen":
                record["suites"][name] = suites.run_gen(
                    args.model, ctx_tokens=args.ctx_tokens, gen_tokens=args.gen_tokens,
                    threads=args.threads, repeats=args.repeats, engine=args.engine,
                    llama_bench_bin=args.llama_bench_bin, extra_args=args.native_arg)
            elif name == "e2e":
                record["suites"][name] = suites.run_e2e(
                    args.model, repeats=args.repeats, threads=args.threads)
            elif name == "answers":
                record["suites"][name] = suites.run_answers(
                    args.model, repeats=args.answer_repeats, threads=args.threads,
                    chat_format=args.chat_format, backend=args.backend,
                    llm_url=args.llm_url)
        except Exception as ex:
            # A suite that cannot run (missing model, no network for the embedder) must not
            # void the suites that CAN — the record keeps the failure explicitly so a later
            # comparison reports "missing" instead of silently narrowing the gate.
            record["errors"][name] = f"{type(ex).__name__}: {ex}"
            print(f"[bench] suite {name} FAILED: {type(ex).__name__}: {ex}", file=sys.stderr)
            if args.verbose:
                traceback.print_exc()
    return record


def cmd_run(args):
    record = _collect(args)
    if record is None:
        return 3
    path = store.save(record)
    print(f"[bench] wrote {path}")
    print(json.dumps(record["suites"], indent=2, ensure_ascii=False))

    # Shout about capability left unused on EVERY run, not only on `fingerprint`: a build
    # that ignores the CPU's widest units caps every number in the record, and a silent cap
    # gets optimized around instead of removed.
    for cpuid_flag, llama_flag in fingerprint.unused_capabilities(record["fingerprint"]):
        print(f"[bench] !! CPU has {cpuid_flag} but the build reports {llama_flag}=0 "
              f"-- lossless headroom, rebuild natively", file=sys.stderr)
    for warning in fingerprint.storage_warnings(record["fingerprint"]):
        print(f"[bench] note: {warning}", file=sys.stderr)

    if args.pin:
        print(f"[bench] pinned baseline -> {store.pin_baseline(record)}")
        return 0

    baseline = store.load_baseline()
    if baseline is None:
        print("[bench] no pinned baseline yet — run with --pin to establish one")
        return 0
    diff = store.compare(baseline, record, tolerance=args.tolerance)
    print()
    print(store.format_report(diff))
    return _EXIT.get(diff["verdict"], 1)


def cmd_compare(args):
    baseline = store.load_baseline()
    if baseline is None:
        print("error: no pinned baseline (run: python -m bench run ... --pin)", file=sys.stderr)
        return 3
    runs = store.list_runs()
    if not runs:
        print("error: no runs recorded yet", file=sys.stderr)
        return 3
    current = store.load(args.current or runs[-1])
    diff = store.compare(baseline, current, tolerance=args.tolerance)
    print(store.format_report(diff))
    return _EXIT.get(diff["verdict"], 1)


def cmd_list(args):
    baseline = store.load_baseline()
    if baseline:
        print(f"baseline: {baseline.get('timestamp')} {baseline.get('label')} "
              f"@ {(baseline.get('fingerprint') or {}).get('git_commit')}")
    for p in store.list_runs():
        rec = store.load(p)
        suites_present = ",".join((rec.get("suites") or {}).keys())
        print(f"  {p.name:44} {rec.get('label',''):20} [{suites_present}]")
    return 0


def cmd_sweep(args):
    try:
        spec = sweep.parse_grid(args.grid)
    except ValueError as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 3
    fp = fingerprint.collect(with_runtime=True)
    quiet = None
    if not args.no_wait:
        quiet = guard.wait_for_quiet(quiet_pct=args.quiet_pct)
    witness = guard.LoadWitness(quiet_pct=args.quiet_pct)
    try:
        with witness:
            cells = sweep.run(args.model, spec, ctx_tokens=args.ctx_tokens,
                              gen_tokens=args.gen_tokens, repeats=args.repeats,
                              engine=args.engine,
                              llama_bench_bin=args.llama_bench_bin,
                              extra_args=tuple(args.native_arg))
    except ValueError as ex:
        # Native grid validation refuses to sweep knobs the native backend can't act on
        # (see sweep._validate_native_grid). Bubble the diagnosis up as a usage error
        # instead of writing an empty record.
        print(f"error: {ex}", file=sys.stderr)
        return 3
    load = witness.report()
    print(sweep.format_report(cells))
    if load.get("contaminated"):
        # A sweep is MORE fragile than a single run: contention hits whichever cell it lands
        # on, so it does not shift the whole grid, it reorders it — and the reported "winner"
        # becomes whichever config happened to run while the box was quiet.
        print(f"\n[bench] !! CONTAMINATED: external CPU peaked at "
              f"{load['external_cpu_pct_peak']}% — the RANKING above is unreliable "
              f"(contention penalises individual cells); re-run on an idle box",
              file=sys.stderr)
    record = {"timestamp": _now_iso(), "label": args.label or "sweep",
              "fingerprint": fp, "fingerprint_key": fingerprint.comparable_key(fp),
              "config": {"grid": spec, "model": args.model, "ctx_tokens": args.ctx_tokens,
                         "gen_tokens": args.gen_tokens, "repeats": args.repeats,
                         "engine": args.engine, "native_args": list(args.native_arg)},
              "quiet_wait": quiet, "load": load, "sweep": cells, "suites": {}}
    print(f"\n[bench] wrote {store.save(record)}")
    return 0 if any(c["metrics"] for c in cells) else 3


def cmd_fingerprint(args):
    fp = fingerprint.collect(with_runtime=True)
    print(json.dumps(fp, indent=2))
    unused = fingerprint.unused_capabilities(fp)
    if unused:
        print("\n!! LEFT ON THE TABLE — this CPU supports SIMD the loaded build does not use:")
        for cpuid_flag, llama_flag in unused:
            print(f"   {cpuid_flag:14} (build reports {llama_flag}=0)")
        print("   A native rebuild is lossless and typically the largest free prefill win.")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run suites and compare against the pinned baseline")
    run.add_argument("--suites", default="retrieval",
                     help="comma list: retrieval,tokenizer,gen,e2e,answers")
    run.add_argument("--model", default=None,
                     help="GGUF path (required for gen/e2e/answers)")
    run.add_argument("--answer-repeats", dest="answer_repeats", type=int, default=1,
                     help="repeats for the 'answers' suite (generation is expensive)")
    run.add_argument("--chat-format", dest="chat_format", default=None,
                     help="override RAG_CHAT_FORMAT (empty string = auto-detect from the GGUF)")
    run.add_argument("--backend", default=None, help="inproc | llama-server | ollama")
    run.add_argument("--llm-url", dest="llm_url", default=None)
    run.add_argument("--tokenizers", default=None, help="comma list of HF tokenizer ids")
    run.add_argument("--label", default=None)
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--ctx-tokens", dest="ctx_tokens", type=int, default=512)
    run.add_argument("--gen-tokens", dest="gen_tokens", type=int, default=32)
    run.add_argument("--threads", type=int, default=None)
    run.add_argument("--hybrid", action="store_true", help="retrieval: add the dense retriever")
    run.add_argument("--engine", default="python", choices=("python", "native"),
                     help="gen suite engine: 'python' drives llama-cpp-python (AVX2 pip "
                          "wheel), 'native' shells out to the official llama-bench binary "
                          "(icelake-dispatched on this CPU). Different engines are recorded "
                          "as different configs so a python baseline never silently gets "
                          "compared to a native run.")
    run.add_argument("--llama-bench-bin", dest="llama_bench_bin", default=None,
                     help="path or command for the llama-bench binary; overrides "
                          "$LLAMA_BENCH_BIN and the built-in hint list")
    run.add_argument("--native-arg", dest="native_arg", action="append", default=[],
                     help="extra arg passed verbatim to llama-bench (repeat for multiple, "
                          "e.g. --native-arg -fa --native-arg on)")
    run.add_argument("--pin", action="store_true", help="pin this record as the new baseline")
    run.add_argument("--tolerance", type=float, default=store.DEFAULT_TOLERANCE)
    run.add_argument("--no-wait", dest="no_wait", action="store_true",
                    help="do not wait for the box to go idle before measuring")
    run.add_argument("--quiet-pct", dest="quiet_pct", type=float,
                    default=guard.DEFAULT_QUIET_PCT,
                    help="external CPU%% above which a run is considered contaminated")
    run.add_argument("--verbose", action="store_true")
    run.set_defaults(func=cmd_run)

    cmp_ = sub.add_parser("compare", help="compare a run (default: latest) to the baseline")
    cmp_.add_argument("--current", default=None)
    cmp_.add_argument("--tolerance", type=float, default=store.DEFAULT_TOLERANCE)
    cmp_.set_defaults(func=cmd_compare)

    ls = sub.add_parser("list", help="list recorded runs")
    ls.set_defaults(func=cmd_list)

    sw = sub.add_parser("sweep", help="auto-tune engine knobs on THIS box and report the optimum")
    sw.add_argument("--model", required=True)
    sw.add_argument("--grid", default="threads=2,4,8",
                    help='e.g. "threads=2,4,8 n_ubatch=128,512 kv_type=f16,q8_0". '
                         'engine=native only supports "threads="; sweep other native flags '
                         'across separate invocations until first-class mapping lands.')
    sw.add_argument("--ctx-tokens", dest="ctx_tokens", type=int, default=512)
    sw.add_argument("--gen-tokens", dest="gen_tokens", type=int, default=32)
    sw.add_argument("--repeats", type=int, default=2)
    sw.add_argument("--label", default=None)
    sw.add_argument("--engine", default="python", choices=("python", "native"),
                    help="sweep cells run through 'python' (llama-cpp-python, AVX2 wheel) or "
                         "'native' (llama-bench, icelake-dispatched on this CPU). Reaches the "
                         "+33%% prefill lever from 2026-07-29 that the python engine cannot.")
    sw.add_argument("--llama-bench-bin", dest="llama_bench_bin", default=None,
                    help="path or command for llama-bench; overrides $LLAMA_BENCH_BIN")
    sw.add_argument("--native-arg", dest="native_arg", action="append", default=[],
                    help="extra arg passed verbatim to llama-bench for EVERY cell (repeat "
                         "for multiple, e.g. --native-arg --load-mode --native-arg none)")
    sw.add_argument("--no-wait", dest="no_wait", action="store_true")
    sw.add_argument("--quiet-pct", dest="quiet_pct", type=float,
                    default=guard.DEFAULT_QUIET_PCT)
    sw.set_defaults(func=cmd_sweep)

    fp = sub.add_parser("fingerprint", help="print this box's fingerprint")
    fp.set_defaults(func=cmd_fingerprint)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
