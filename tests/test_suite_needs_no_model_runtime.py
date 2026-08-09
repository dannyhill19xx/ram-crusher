"""The test suite must not need llama-cpp-python.

CI's fast job stops installing it (`.github/workflows/tests.yml`), because it has no manylinux
wheel and pip compiles it from source for ~6 minutes in a job that never imports it. That saving
is only safe while the suite genuinely does not need the package, and "genuinely does not" is a
property that decays the first time someone writes a test which loads a real model.

Without this file the decay shows up as an ImportError in CI naming a module nobody edited. With
it, the failure says what to do instead: move that test into the `wheel` job, which installs the
package for real and is where model-loading belongs.

Scope, stated honestly: collection-time imports are caught here, runtime ones are not. A test that
calls `make_stream_fn` and loads a GGUF passes this file and fails in CI. Catching that too would
mean running the whole suite twice, which costs more than the six minutes being saved.
"""
import pathlib
import subprocess
import sys
import textwrap

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]

# The one legitimate module-scope import. `ramcrusher/cli.py` is a research entry point, not part
# of the engine, and nothing under tests/ imports it.
ALLOWED_EAGER_IMPORT = {"ramcrusher/cli.py"}

BLOCKER = '''\
import sys
class _Blocker:
    def find_spec(self, name, path=None, target=None):
        if name == "llama_cpp" or name.startswith("llama_cpp."):
            raise ImportError(
                "llama_cpp is deliberately unavailable: see tests/test_suite_needs_no_model_runtime.py")
        return None
sys.meta_path.insert(0, _Blocker())
'''


def _module_scope_llama_importers():
    import ast
    found = []
    for pkg in ("service", "ramcrusher", "calc", "tests"):
        for f in sorted((REPO / pkg).glob("*.py")):
            rel = f.relative_to(REPO).as_posix()
            if rel in ALLOWED_EAGER_IMPORT:
                continue
            for node in ast.parse(f.read_text(encoding="utf-8"), filename=str(f)).body:
                names = []
                if isinstance(node, __import__("ast").Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, __import__("ast").ImportFrom):
                    names = [node.module or ""]
                if any(n.startswith("llama_cpp") for n in names):
                    found.append(f"{rel}:{node.lineno}")
    return found


def test_nothing_imports_the_model_runtime_at_module_scope():
    """The engine loads llama_cpp inside functions. That is what makes the whole arrangement work:
    every module here imports cleanly on a box with no compiler."""
    eager = _module_scope_llama_importers()
    assert not eager, (
        "these import llama_cpp at module scope, so importing them needs the compiled package:\n  "
        + "\n  ".join(eager)
        + "\nMove the import inside the function that uses it, as service/llm.py does.")


def test_the_whole_suite_still_collects_without_the_model_runtime(tmp_path):
    """The check that actually protects the CI saving: pytest must be able to collect every test
    with the package made unimportable."""
    site = tmp_path / "blocker"
    site.mkdir()
    (site / "sitecustomize.py").write_text(BLOCKER, encoding="utf-8")

    import os
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join([str(site), str(REPO)])

    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q",
                        "-p", "no:cacheprovider", str(REPO / "tests")],
                       capture_output=True, text=True, cwd=REPO, env=env, timeout=600)
    assert r.returncode == 0, textwrap.dedent(f"""\
        Collection failed with llama_cpp unavailable, so CI's fast job can no longer skip
        installing it. Either move the import inside the function that needs it, or move the test
        to the `wheel` job in .github/workflows/tests.yml, which installs the package for real.

        {r.stdout[-2000:]}
        {r.stderr[-2000:]}""")


def test_the_blocker_itself_works(tmp_path):
    """A guard whose instrument is broken proves nothing. This suite has been fooled by exactly
    that: the first attempt at the measurement above put the blocker on a bash-style /tmp path
    that Windows Python never read, so `import llama_cpp` succeeded and the run looked like
    evidence. It was not."""
    site = tmp_path / "blocker"
    site.mkdir()
    (site / "sitecustomize.py").write_text(BLOCKER, encoding="utf-8")

    import os
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(site)
    r = subprocess.run([sys.executable, "-c", "import llama_cpp"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode != 0 and "deliberately unavailable" in r.stderr, (
        "the import blocker did not block anything, so the test above is vacuous:\n" + r.stderr)
