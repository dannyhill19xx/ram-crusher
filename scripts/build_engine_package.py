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

# Runtime dependencies of the engine. Narrower than service/requirements.txt on purpose: psycopg is
# the club tenant's Postgres ETL and flashrank is the reranker, neither of which the engine's own
# modules import.
DEPENDENCIES = [
    "pydantic==2.*",
    "llama-cpp-python==0.3.*",
    "snowballstemmer==2.*",
    "httpx==0.27.*",
]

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
    ap.add_argument("--version", default="0.1.0")
    ap.add_argument("--out", default=str(REPO / "dist"))
    ap.add_argument("--stage-only", action="store_true",
                    help="lay out the package without building a wheel (for tests)")
    args = ap.parse_args()

    staging = REPO / ".engine-build"
    stage(staging)
    (staging / "pyproject.toml").write_text(
        PYPROJECT.format(version=args.version,
                         deps="\n".join(f'    "{d}",' for d in DEPENDENCIES)),
        encoding="utf-8")

    if args.stage_only:
        print(staging)
        return 0

    r = subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", args.out],
                       cwd=staging)
    if r.returncode:
        return r.returncode
    for w in sorted(pathlib.Path(args.out).glob("ramcrusher_engine-*.whl")):
        print(f"{w}  {w.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
