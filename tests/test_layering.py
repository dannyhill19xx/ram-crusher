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
"""
import ast
import re
from pathlib import Path

import pytest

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
    """Two customers' adapters must stay independent, or delivering one leaks the other."""
    for adapter in ("atlanty", "legal"):
        root = REPO / "integrations" / adapter
        if not root.exists():
            continue
        other = "legal" if adapter == "atlanty" else "atlanty"
        for path in _py_files(root):
            src = path.read_text(encoding="utf-8")
            assert f"integrations.{other}" not in src, \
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

LEGAL_API = {"RagConfig", "make_stream_fn", "build_index", "retrieve_and_pack", "search_clauses",
             "clause_numbers_in", "make_token_counter", "clause_bodies"}


def test_the_legal_app_uses_a_small_frozen_engine_api():
    """The delivery contract. A compiled/withheld engine is only practical if the app depends on a
    handful of documented symbols; measured on 2026-07-31 it was exactly four plus the legal-only
    modules that belong in the app itself. `search_clauses` joined deliberately on 2026-08-01 (spec
    §5, docs/superpowers/specs/2026-08-01-legal-precedent-search-design.md): the search-first home
    screen needs the part-level hits `retrieve_and_pack` does not expose (it packs prompt text under
    a budget; a human reading results needs doc_id/page/clause_nums, unpacked). `clause_numbers_in`
    joined the same day (task 9, the /legal/doc citation-following view): the document view renders
    the SAME per-part citation format the search hit already used (`format_citation` takes
    `clause_nums`), and re-deriving clause numbers with new, app-local regex would both duplicate
    service/structure.py's sentence-boundary logic and risk drifting from the search page's
    numbering for identical text. `make_token_counter` joined on 2026-08-02: without the MODEL'S
    OWN tokenizer the app cannot tell a summary that finished from one that ran out of budget, and
    it showed a sentence ending mid-word ("...с согласия Заказчика. 8. Зак") as a complete summary.
    Counting with anything but the model's own vocabulary would be a guess, and a guess is what
    this symbol exists to avoid. `clause_bodies` joined on 2026-08-03 for the same reason one step
    further on: the app must VERIFY a clause a model cites against that clause's own text, and the
    mapping from number to text is a property of the document, which lives in the engine. Deriving
    it app-side would duplicate service/structure.py's sentence-boundary rule and let the renderer
    recognise a citation the splitter would not. If this set grows again, the boundary is eroding and shipping the
    engine as an opaque artifact gets harder — update deliberately, not by drift."""
    legal = REPO / "integrations" / "legal"
    if not legal.exists():
        pytest.skip("legal app not present")
    used = set()
    for path in _py_files(legal):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("service."):
                used.update(a.name for a in node.names)
    # Legal-only modules still living in service/ are a known, tracked debt: they move INTO the app.
    legal_only = {"extract", "extract_fields", "review_document", "draft_from_template",
                  "map_reduce_summarize", "ingest_document", "pages_to_docs",
                  "resolve_budget_unit", "Streamer"}
    unexpected = used - LEGAL_API - legal_only
    assert not unexpected, (
        f"the legal app reaches into new engine internals: {sorted(unexpected)}. "
        f"Either add it to the documented API or keep it inside the app.")


# The research-core modules the ENGINE genuinely needs, and therefore the only ones that travel
# with a delivery. Measured 2026-08-06 by walking the transitive import closure from the legal app:
#
#   service/config.py -> calc.ram_crusher_model (ModelProfile), ramcrusher.budget (MemoryBudget)
#   service/rag.py    -> ramcrusher.store, ramcrusher.retriever, ramcrusher.policy
#
# 4 of ramcrusher's 22 modules and 1 of calc's. What does NOT travel is the part that matters:
# sparse_attn, kvpages, gc_collector, kv_offload, swarm, sybil, reputation, tiered, head_gate --
# the crown jewels stay home. What travels is plumbing: a store, a retriever, a knapsack policy,
# a memory budget, a model profile.
DELIVERED_CORE = {"ramcrusher.budget", "ramcrusher.store", "ramcrusher.retriever",
                  "ramcrusher.policy", "calc.ram_crusher_model"}


def _transitive_service_closure():
    """Every service/ module reachable from the legal app, following service->service imports."""
    seen, queue = set(), []
    for path in _py_files(REPO / "integrations" / "legal"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("service."):
                queue.append(node.module.split(".")[1])
    while queue:
        mod = queue.pop()
        if mod in seen:
            continue
        seen.add(mod)
        f = ENGINE / f"{mod}.py"
        if not f.exists():
            continue
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"), filename=str(f))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("service."):
                queue.append(node.module.split(".")[1])
    return seen


def _core_modules_reached():
    reached = set()
    for mod in _transitive_service_closure():
        f = ENGINE / f"{mod}.py"
        if not f.exists():
            continue
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"), filename=str(f))):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for n in names:
                if n.split(".")[0] in {"ramcrusher", "calc"}:
                    reached.add(".".join(n.split(".")[:2]))
    return reached


def test_the_legal_app_does_not_reach_the_research_core_directly():
    legal = REPO / "integrations" / "legal"
    if not legal.exists():
        pytest.skip("legal app not present")
    for path in _py_files(legal):
        imported = _imported_top_levels(path)
        assert not (imported & {"ramcrusher", "calc"}), \
            f"{path.relative_to(REPO)} pulls the research core into a customer delivery"


def test_only_the_documented_core_modules_travel_with_a_delivery():
    """The claim this file used to make -- "the crown jewels never enter the customer's box" -- was
    checked only against the app's DIRECT imports, and was false as written: the ENGINE pulls the
    core, so running the app requires it. What is true, and is what now gets asserted, is that the
    set it pulls is small, named, and contains no research module.

    A new core dependency inside service/ is a delivery decision, not an implementation detail: it
    decides what leaves the building. This makes it a build failure instead of a discovery."""
    legal = REPO / "integrations" / "legal"
    if not legal.exists():
        pytest.skip("legal app not present")
    unexpected = _core_modules_reached() - DELIVERED_CORE
    assert not unexpected, (
        f"the engine acquired a new research-core dependency: {sorted(unexpected)}. Every one of "
        f"these ships to the customer with the app -- add it to DELIVERED_CORE deliberately, or "
        f"keep it out of service/.")


def test_the_documented_set_is_not_stale():
    """A name left in DELIVERED_CORE after the dependency is gone quietly widens what may ship."""
    legal = REPO / "integrations" / "legal"
    if not legal.exists():
        pytest.skip("legal app not present")
    assert _core_modules_reached() == DELIVERED_CORE, (
        "DELIVERED_CORE no longer matches what the engine actually reaches")


def test_the_delivered_core_carries_no_research_module():
    """The half that actually protects the crown jewels."""
    research = {"sparse_attn", "kvpages", "gc_collector", "kv_offload", "swarm", "sybil",
                "reputation", "tiered", "head_gate", "diloco", "placement", "probes", "net"}
    for dotted in DELIVERED_CORE:
        assert dotted.split(".")[1] not in research, f"{dotted} is research, not plumbing"
