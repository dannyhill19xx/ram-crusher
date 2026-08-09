# -*- coding: utf-8 -*-
"""Build the `ramcrusher-engine` wheel: the part a customer's application may depend on.

Built from an explicit STAGING LIST, not from the repository minus exclusions. The difference
matters commercially: with a deny-list, every module added to `ramcrusher/` later ships by default
and someone has to notice. With an allow-list, a new module ships only when a human writes its name
here, and `tests/test_engine_package.py` fails if the list and the code disagree.

What travels, measured 2026-08-06 by walking the transitive import closure of the whole engine:

    service/            all of it -- this IS the engine
    ramcrusher/         budget, store, retriever, policy   (4 of 22)
    calc/               ram_crusher_model                  (1)

What stays home is the research: sparse_attn, kvpages, gc_collector, kv_offload, swarm, sybil,
reputation, tiered, head_gate, diloco. The engine does not import them, and the wheel must not
contain them.
"""
import argparse
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]

# The allow-list. A name here is a decision that this module leaves the building.
CORE_MODULES = {
    "ramcrusher": ["budget.py", "store.py", "retriever.py", "policy.py"],
    "calc": ["ram_crusher_model.py"],
}

# Runtime dependencies, keyed by the name the code IMPORTS so the two can be compared mechanically.
#
# This list was wrong in one direction on 2026-08-06 and the comment above it asserted the opposite:
# it claimed flashrank was excluded because "the engine's own modules do not import it", while
# service/rerank.py imports it. Six packages were missing in total. Nothing failed, because the one
# application consuming the wheel happens to declare four of them itself and the other two sit
# behind lazy imports -- which is precisely how this stays invisible until a second consumer, or a
# customer who calls PDF ingestion, hits an ImportError on a machine with no internet.
#
# Everything the packaged engine imports is declared, including the lazy ones. A lazy import is a
# STARTUP-COST optimisation, not a statement that the package is optional: `detect_total_ram_bytes`
# silently returns 0 without psutil, so the memory budget stops sizing itself and no one is told.
# For an offline appliance, a package absent at the customer's site is the expensive failure; a few
# MB of wheel is not. tests/test_engine_package.py asserts this equals the real import set.
#
# psycopg is deliberately absent: it is the club tenant's Postgres ETL and no shipped module
# imports it. That exclusion is real -- it was the flashrank half of the claim that was false.
DEPENDENCIES = {
    "pydantic": "pydantic==2.*",                    # service/app.py, module scope
    "fastapi": "fastapi==0.115.*",                  # service/app.py, module scope
    "fastembed": "fastembed==0.4.*",                # service/embed.py, cache.py -- the index
    "llama_cpp": "llama-cpp-python==0.3.*",         # service/llm.py, in-process backend
    "httpx": "httpx==0.27.*",                       # service/llm.py, llama-server backend
    "snowballstemmer": "snowballstemmer==2.*",      # ramcrusher/retriever.py, RU stemming
    "flashrank": "flashrank==0.2.*",                # service/rerank.py, default reranker
    "psutil": "psutil==6.*",                        # service/config.py, RAM detection
    "pypdf": "pypdf==6.*",                          # service/documents.py, PDF ingestion
    "docx": "python-docx==1.*",                     # service/documents.py, DOCX ingestion
}

PYPROJECT = '''\
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "ramcrusher-engine"
version = "{version}"
description = "RAM Crusher inference engine: retrieval, structure-aware chunking, generation seam"
requires-python = ">=3.10"
dependencies = [
{deps}
]

[tool.setuptools]
packages = ["service", "ramcrusher", "calc"]
'''


def stage(dest: pathlib.Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    shutil.copytree(REPO / "service", dest / "service",
                    ignore=shutil.ignore_patterns("__pycache__", "requirements.txt"))
    for pkg, modules in CORE_MODULES.items():
        out = dest / pkg
        out.mkdir()
        (out / "__init__.py").write_text(
            f'"""Subset of `{pkg}` the engine needs. See scripts/build_engine_package.py."""\n',
            encoding="utf-8")
        for m in modules:
            shutil.copy2(REPO / pkg / m, out / m)


def main() -> int:
    ap = argparse.ArgumentParser()
    # Bumped to 0.1.1 on 2026-08-06 when six missing runtime dependencies were declared. The
    # application pins `ramcrusher-engine==0.1.*`, so the two stay compatible; the bump exists so
    # a vendored 0.1.0 is distinguishable from a wheel that actually installs its own dependencies.
    ap.add_argument("--version", default="0.1.1")
    ap.add_argument("--out", default=str(REPO / "dist"))
    ap.add_argument("--stage-only", action="store_true",
                    help="lay out the package without building a wheel (for tests)")
    args = ap.parse_args()

    staging = REPO / ".engine-build"
    stage(staging)
    (staging / "pyproject.toml").write_text(
        PYPROJECT.format(version=args.version,
                         deps="\n".join(f'    "{d}",' for d in sorted(DEPENDENCIES.values()))),
        encoding="utf-8")

    if args.stage_only:
        print(staging)
        return 0

    # Resolved before use, because `build` runs with cwd=staging while the reporting loop below
    # runs from wherever the script was invoked. A RELATIVE --out therefore meant two different
    # directories: `--out dist` from CI put the wheel in .engine-build/dist/, the loop looked in
    # ./dist/, found nothing, printed nothing and RETURNED ZERO. CI called that a successful build
    # and failed one step later trying to install a file that was never there. The default is
    # absolute, which is why this survived every local run.
    out = pathlib.Path(args.out).resolve()

    r = subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(out)],
                       cwd=staging)
    if r.returncode:
        return r.returncode

    built = sorted(out.glob("ramcrusher_engine-*.whl"))
    if not built:
        print(f"build reported success but produced no wheel in {out}", file=sys.stderr)
        return 1
    for w in built:
        print(f"{w}  {w.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
