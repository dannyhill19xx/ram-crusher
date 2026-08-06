"""What leaves the building.

The commercial requirement is that a customer receives the legal APPLICATION while the ENGINE stays
ours. Once the app lives in its own repository and depends on a wheel, the wheel's contents ARE the
delivery boundary — so they are asserted here rather than trusted to a build script.

`scripts/build_engine_package.py` uses an explicit allow-list. That choice is the point: with a
deny-list, every module added to `ramcrusher/` later would ship by default and someone would have
to notice. These tests fail when the list and the code disagree in either direction.
"""
import ast
import os
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
BUILDER = REPO / "scripts" / "build_engine_package.py"

RESEARCH = {"sparse_attn", "kvpages", "gc_collector", "kv_offload", "swarm", "sybil",
            "reputation", "tiered", "head_gate", "diloco", "placement", "probes", "net",
            "session", "engine", "cli", "window", "gguf_meta"}


def _builder_constant(name):
    tree = ast.parse(BUILDER.read_text(encoding="utf-8"), filename=str(BUILDER))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in the builder")


def _allow_list():
    return _builder_constant("CORE_MODULES")


def _third_party_imports(staged):
    """Every non-stdlib, non-engine top-level package the staged tree imports, lazy ones included.

    Lazy imports are the whole reason this needs a test. A package imported inside a function does
    not fail at install time or at `import service.x` -- it fails the first time a customer calls
    the feature, on a machine with no internet.
    """
    local = {"service", "ramcrusher", "calc"}
    found = {}
    for f in sorted(staged.rglob("*.py")):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"), filename=str(f))):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for n in names:
                top = n.split(".")[0]
                if top not in sys.stdlib_module_names and top not in local:
                    found.setdefault(top, set()).add(str(f.relative_to(staged)))
    return found


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    r = subprocess.run([sys.executable, str(BUILDER), "--stage-only"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stderr
    return pathlib.Path(r.stdout.strip().splitlines()[-1])


def test_the_package_carries_the_whole_engine(staged):
    shipped = {p.name for p in (staged / "service").glob("*.py")}
    here = {p.name for p in (REPO / "service").glob("*.py")}
    assert shipped == here, f"service/ differs between repo and package: {shipped ^ here}"


def test_the_package_carries_only_the_named_core_modules(staged):
    for pkg, modules in _allow_list().items():
        shipped = {p.name for p in (staged / pkg).glob("*.py")} - {"__init__.py"}
        assert shipped == set(modules), (
            f"{pkg}/ in the package is {sorted(shipped)}, the allow-list says {sorted(modules)}")


def test_no_research_module_is_in_the_package(staged):
    """The crown jewels. A name here appearing in a delivery is the failure this whole boundary
    exists to prevent."""
    for pkg in ("ramcrusher", "calc"):
        for p in (staged / pkg).glob("*.py"):
            assert p.stem not in RESEARCH, f"{pkg}/{p.name} is research and must not ship"


def test_the_allow_list_covers_everything_the_engine_actually_imports(staged):
    """A missing name is an ImportError at the customer's site, which is the worst place to find
    it. Walks the packaged engine and checks every core import resolves inside the package."""
    missing = set()
    for f in (staged / "service").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"), filename=str(f))):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for n in names:
                parts = n.split(".")
                if parts[0] in ("ramcrusher", "calc"):
                    if not (staged / parts[0] / f"{parts[1]}.py").exists():
                        missing.add(n)
    assert not missing, f"the engine imports these but the package omits them: {sorted(missing)}"


def test_the_allow_list_has_nothing_the_engine_stopped_using(staged):
    """A stale name silently widens what ships."""
    used = set()
    for f in (staged / "service").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"), filename=str(f))):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for n in names:
                parts = n.split(".")
                if parts[0] in ("ramcrusher", "calc"):
                    used.add((parts[0], f"{parts[1]}.py"))
    listed = {(pkg, m) for pkg, mods in _allow_list().items() for m in mods}
    assert listed == used, f"allow-list vs actual imports differ: {sorted(listed ^ used)}"


def test_every_package_the_engine_imports_is_declared_as_a_dependency(staged):
    """The failure this catches actually shipped. DEPENDENCIES named four packages while the
    packaged engine imported ten: fastapi (module scope in service/app.py), fastembed, flashrank,
    psutil, pypdf and python-docx were all missing, and the builder's own comment claimed flashrank
    was excluded because no shipped module imported it -- service/rerank.py does.

    It stayed invisible because the single consuming application declares four of them in its own
    pyproject and the rest are lazy. A second consumer, or a customer calling PDF ingestion inside
    an offline appliance, is where it would have surfaced.
    """
    undeclared = {k: sorted(v) for k, v in _third_party_imports(staged).items()
                  if k not in _builder_constant("DEPENDENCIES")}
    assert not undeclared, (
        f"the packaged engine imports these but the wheel does not require them: {undeclared}")


def test_no_dependency_is_declared_that_the_engine_stopped_importing(staged):
    """A stale requirement drags a package -- and its licence, and its size -- into every delivery
    for no reason. psycopg was correctly kept out on exactly this ground."""
    stale = set(_builder_constant("DEPENDENCIES")) - set(_third_party_imports(staged))
    assert not stale, f"declared but never imported by the packaged engine: {sorted(stale)}"


def test_the_packaged_engine_imports_without_the_rest_of_the_repo(staged):
    """The delivery test: the package must work with nothing else on the path."""
    code = ("import sys; "
            "assert not any('RAM Crusher' in p and '.engine-build' not in p for p in sys.path[1:]),"
            " sys.path; "
            "import service.rag, service.config, service.structure, service.llm; print('ok')")
    # The real environment minus PYTHONPATH: wiping it entirely stops Python starting at all on
    # Windows (it needs SystemRoot to seed hashing), which fails the test for the wrong reason.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(staged)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=staged, env=env)
    assert "ok" in r.stdout, f"the packaged engine cannot import standalone:\n{r.stderr[-1500:]}"
