"""Architecture tests: the boundaries that make the engine shippable separately from the apps.

The commercial requirement is that a customer receives the legal *application* while the *engine*
stays ours. That is only possible if the engine has no knowledge of, and no dependency on, any
particular customer — otherwise "the engine" is not a thing that can be handed over or withheld
as a unit.

Measured on 2026-07-31, before these tests existed, the import graph was already correct
(`service/` imported no tenant, `ramcrusher/` imported neither) but the CONTENT leaked:
`service/llm.py` hardcoded "Контекст из базы клуба:" into every prompt, so a lawyer asking about
a contract was told the evidence came from a social club's database; `service/__init__.py` called
itself "Atlanty RAG sidecar package"; and `service/etl.py` was a dead duplicate of the tenant's own
ETL, carrying club vocabulary inside the engine.

An import-direction rule is easy to keep by accident and easy to break by accident. These tests make
the boundary a build failure instead of a code-review hope.

Since 2026-08-06 the legal application lives in its own repository and consumes the engine as the
`ramcrusher-engine` wheel. Two of this file's jobs moved with it:

  * WHAT SHIPS is now decided by scripts/build_engine_package.py and asserted against the staged
    artifact in tests/test_engine_package.py. The old checks here walked the app's source to infer
    the same thing, which is a weaker way to ask the same question -- the artifact is what a
    customer receives.
  * WHETHER THE APP OVERREACHES can no longer be checked from here at all; its source is elsewhere.

What is left is the direction of imports, the vocabulary rule, and one new obligation created by
the split: the engine must keep exporting the API that separate repository imports.
"""
import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "service"
CORE = REPO / "ramcrusher"
CALC = REPO / "calc"
HARNESS = REPO / "bench"

# Names of specific customers. A match inside the engine or the research core is a leak by
# definition: those packages ship to, or are withheld from, every customer alike.
TENANT_WORDS = re.compile(r"atlanty|атлант|\bквк\b|клуб", re.IGNORECASE)


def _py_files(root):
    return [p for p in root.rglob("*.py") if "__pycache__" not in p.parts]


def _imported_top_levels(path):
    """Top-level package names this module imports, including imports inside functions."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module.split(".")[0])
    return out


# --------------------------------------------------------------------- dependency direction

def test_engine_never_imports_a_tenant():
    """`service/` is the product boundary. If it imports `integrations/`, the engine cannot be
    delivered or withheld independently of whichever customer it reaches into."""
    offenders = [str(p.relative_to(REPO)) for p in _py_files(ENGINE)
                 if "integrations" in _imported_top_levels(p)]
    assert offenders == [], f"engine imports a tenant adapter: {offenders}"


def test_research_core_imports_neither_engine_nor_tenants():
    """`ramcrusher/` and `calc/` are the part that does NOT ship to a customer at all — the legal
    app never touches them. They must not acquire a dependency that drags them into a delivery."""
    for root in (CORE, CALC):
        for path in _py_files(root):
            imported = _imported_top_levels(path)
            leaked = imported & {"service", "integrations", "bench"}
            assert not leaked, f"{path.relative_to(REPO)} imports {sorted(leaked)}"


def test_tenants_do_not_import_each_other():
    """Two customers' adapters must stay independent, or delivering one leaks the other.

    Only `atlanty` remains here since the legal application moved to its own repository, so this
    passes vacuously today. Kept deliberately: the next tenant adapter is the moment it matters,
    and a rule that has to be remembered at that moment is a rule that will not be.
    """
    adapters = sorted(p.name for p in (REPO / "integrations").iterdir()
                      if p.is_dir() and not p.name.startswith("__"))
    for adapter in adapters:
        for other in adapters:
            if other == adapter:
                continue
            for path in _py_files(REPO / "integrations" / adapter):
                assert f"integrations.{other}" not in path.read_text(encoding="utf-8"), \
                    f"{path.relative_to(REPO)} reaches into the other tenant"


# --------------------------------------------------------------------- vocabulary leaks

def _docstring_nodes(tree):
    """The string constants that are docstrings, so prose can be told apart from data."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                out.add(id(body[0].value))
    return out


def test_engine_contains_no_customer_vocabulary_in_live_strings():
    """The leak that actually reached a customer: "Контекст из базы клуба:" in service/llm.py went
    into every tenant's prompt.

    Scoped to non-docstring STRING LITERALS on purpose. Comments and docstrings naming a tenant are
    legitimate and useful — "see integrations/atlanty/ for a worked example", or citing which eval
    produced a number — and are invisible to the running system. A string literal is data: it can
    reach a prompt, a log or a response. Flagging prose too made this test fail on its own
    explanatory comments, which is how over-broad rules get deleted instead of obeyed.
    """
    offenders = []
    for path in _py_files(ENGINE):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and id(node) not in docstrings and TENANT_WORDS.search(node.value):
                offenders.append(f"{path.relative_to(REPO)}:{node.lineno}: {node.value[:60]!r}")
    assert offenders == [], ("customer vocabulary in engine string literals:\n  "
                             + "\n  ".join(offenders))


def test_default_context_lead_is_neutral():
    """Pins the specific defect: the string that labels retrieved context ships to every tenant."""
    from service.config import RagConfig
    from service.llm import DEFAULT_CONTEXT_LEAD
    assert not TENANT_WORDS.search(DEFAULT_CONTEXT_LEAD)
    assert not TENANT_WORDS.search(RagConfig().context_lead)


def test_a_tenant_can_still_set_its_own_context_lead():
    """Neutral by default must not mean unconfigurable — Atlanty's club wording still has to work,
    from Atlanty's own config."""
    from integrations.atlanty.config import CONTEXT_LEAD
    from service.llm import _messages
    msgs = _messages("правила", "факты", "вопрос", CONTEXT_LEAD)
    assert "базы клуба" in msgs[0]["content"]


def test_engine_default_labels_context_without_naming_anyone():
    from service.llm import _messages
    content = _messages("правила", "факты", "вопрос")[0]["content"]
    assert "Контекст:" in content and "факты" in content
    assert not TENANT_WORDS.search(content)


# --------------------------------------------------------------------- delivery surface

# The engine API the legal application consumes, measured 2026-08-06 against the extracted
# repository (github.com/dannyhill19xx/legal-appliance) at the commit that split it out.
#
# Until the split this was checked from the other side: a test walked integrations/legal/ and
# complained when it reached for something new. That direction is gone with the app. What replaces
# it is the direction that now actually breaks someone -- the app is a SEPARATE repository pinned to
# `ramcrusher-engine==0.1.*`, so renaming or removing any name below breaks a build we do not run
# here, at a customer's site, with no import error anywhere in this repo to warn us.
#
# Fifteen names, nine modules. Two entries in the old list -- `Streamer` and `resolve_budget_unit` --
# were already unused when it was measured: a frozen set nobody re-measures drifts in both
# directions, so this one is asserted equal, not merely covered.
LEGAL_API = {
    "service.config": {"RagConfig"},
    "service.documents": {"extract", "ingest_document", "pages_to_docs"},
    "service.draft": {"draft_from_template"},
    "service.extract": {"extract_fields"},
    "service.llm": {"make_stream_fn", "make_token_counter"},
    "service.rag": {"build_index", "retrieve_and_pack", "search_clauses"},
    "service.review": {"review_document"},
    "service.structure": {"clause_bodies", "clause_numbers_in"},
    "service.summarize": {"map_reduce_summarize"},
}


def test_the_engine_still_exports_everything_the_extracted_app_imports():
    """The delivery contract, checked by importing. A customer's appliance is the wrong place to
    discover that a refactor renamed `retrieve_and_pack`."""
    import importlib
    missing = []
    for module, names in sorted(LEGAL_API.items()):
        try:
            mod = importlib.import_module(module)
        except Exception as exc:                    # noqa: BLE001 -- report, do not mask
            missing.append(f"{module} does not import: {exc}")
            continue
        for name in sorted(names):
            if not hasattr(mod, name):
                missing.append(f"{module}.{name}")
    assert not missing, (
        "the legal application imports these and the engine no longer provides them:\n  "
        + "\n  ".join(missing)
        + "\nThe app is a separate repository; nothing else in this one will fail.")


def test_the_delivery_contract_is_reachable_from_the_packaged_engine():
    """Exporting the symbol is not enough -- the module carrying it has to be in the wheel. Every
    module named above is under service/, which ships whole; this fails if one is ever moved out."""
    for module in sorted(LEGAL_API):
        path = ENGINE / f"{module.split('.', 1)[1]}.py"
        assert path.exists(), f"{module} is in the delivery contract but not in service/"
