"""The delivery contract: what the legal application is entitled to rely on.

The application lives in github.com/dannyhill19xx/legal-appliance and depends on this repository
through the `ramcrusher-engine` wheel, pinned to `0.1.*`. That makes every name below a promise to
a build this repository never runs. Break one and nothing here fails -- no import error, no red
test -- until someone installs the new wheel next to the old app.

Measured 2026-08-06 by walking the application's source: 15 symbols in 9 modules, and for each one
the arguments it actually passes at its call sites.

WHAT THIS FILE CAN AND CANNOT SEE
---------------------------------
It checks the *shape of the call*: the symbol exists, the positional parameters the app relies on
are still in that order, the keywords it passes are still accepted, and no parameter it omits has
become required. Those are all statically decidable from a signature.

It cannot check the *shape of what comes back*. Six of the fifteen carry no return annotation, and
an annotation would not catch `search_clauses` starting to return `clause_num` where it used to
return `clause_nums`. That half is covered by `.github/workflows/engine-contract.yml`, which
installs a freshly built wheel next to the real application and runs its 310 tests. Signature
freezing is the cheap half; running the consumer is the honest half. Neither replaces the other.

WHAT IS DELIBERATELY ALLOWED
----------------------------
Adding a new optional parameter, renaming a parameter the app never passes, or widening a type.
A contract that failed on those would be an equality check on the whole signature, and the first
harmless addition would teach everyone to update the expected value without reading it.
"""
import importlib
import inspect

import pytest

# dotted name -> (positional parameters the app passes, in order;
#                 keywords the app passes;
#                 return annotation as of the freeze, or None if the function carries none)
#
# Generated from the live signatures against the application's measured call sites, then frozen.
# `pages_to_docs` passes `source` by keyword even though it is the second positional parameter --
# recorded as the app writes it, not as the signature happens to allow.
CONTRACT = {
    "service.config.RagConfig": (
        [],
        ["chat_format", "max_tokens", "model_key", "model_path", "n_ctx", "threads"],
        "None"),
    "service.documents.extract": (
        ["path"], [], "List[dict]"),
    "service.documents.ingest_document": (
        ["path"], ["domain"], "List[dict]"),
    "service.documents.pages_to_docs": (
        ["pages"], ["kind", "source", "structure_aware"], "List[dict]"),
    "service.draft.draft_from_template": (
        ["stream_fn", "template", "context"], [], "<class 'str'>"),
    "service.extract.extract_fields": (
        ["stream_fn", "text", "fields"], ["max_tokens"], "<class 'dict'>"),
    "service.llm.make_stream_fn": (
        [], ["cfg"], None),
    "service.llm.make_token_counter": (
        ["cfg"], [], None),
    "service.rag.build_index": (
        ["docs"], ["dense_abstain_floor", "dense_weight", "embed_fns"],
        "<class 'ramcrusher.store.ContextStore'>"),
    "service.rag.retrieve_and_pack": (
        ["store", "question"], ["budget_tokens", "domain", "fresh"], None),
    "service.rag.search_clauses": (
        ["store", "query"], ["k", "kinds"], None),
    "service.review.review_document": (
        ["stream_fn", "text"], [], "<class 'dict'>"),
    "service.structure.clause_bodies": (
        ["text"], [], None),
    "service.structure.clause_numbers_in": (
        ["text"], [], None),
    "service.summarize.map_reduce_summarize": (
        ["chunks", "stream_fn"], ["count_tokens", "max_map_tokens"], "<class 'dict'>"),
}

CONTRACT_IDS = sorted(CONTRACT)


def _resolve(dotted):
    """The symbol, or a clean failure naming it.

    A bare getattr raised AttributeError from inside every parametrised test, so a renamed symbol
    reported five errors about `_resolve` and none about the contract. The message is the point:
    whoever renamed it should read what they broke, not a traceback.
    """
    module, name = dotted.rsplit(".", 1)
    try:
        mod = importlib.import_module(module)
    except Exception as exc:                        # noqa: BLE001 -- report, do not mask
        pytest.fail(f"{module} is in the delivery contract and does not import: {exc}")
    if not hasattr(mod, name):
        pytest.fail(f"{module} no longer provides {name}, which the legal application imports. "
                    f"The app is a separate repository -- nothing else here will fail.")
    return getattr(mod, name), module, name


def _annotation_name(annotation):
    """The FULL string form, deliberately.

    The first version used `getattr(annotation, "__name__", ...)`, which collapses `List[Page]` and
    `List[dict]` to the same `"List"`. Changing a return type from one to the other then passed --
    found by making exactly that change and watching the guard stay green.
    """
    if annotation is inspect.Signature.empty:
        return None
    return str(annotation).replace("typing.", "")


@pytest.mark.parametrize("dotted", CONTRACT_IDS)
def test_the_symbol_still_exists(dotted):
    """The blunt half. A rename is invisible here and fatal at the customer's site."""
    obj, module, name = _resolve(dotted)
    assert obj is not None, f"{module} no longer provides {name}"


@pytest.mark.parametrize("dotted", CONTRACT_IDS)
def test_the_positional_parameters_keep_their_names_and_order(dotted):
    """Order, not just membership. Swapping two same-typed parameters -- `(store, question)` into
    `(question, store)` -- passes every existence check, type-checks nowhere, and silently searches
    for the store inside the question."""
    expected = CONTRACT[dotted][0]
    if not expected:
        return
    obj, _, _ = _resolve(dotted)
    params = list(inspect.signature(obj).parameters.values())
    actual = [p.name for p in params
              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)][:len(expected)]
    assert actual == expected, (
        f"{dotted} takes {actual} positionally; the application passes {expected} in that order")


@pytest.mark.parametrize("dotted", CONTRACT_IDS)
def test_the_keywords_the_application_passes_are_still_accepted(dotted):
    """A keyword-only parameter that is renamed, or demoted to positional-only, raises TypeError at
    the call site rather than anywhere a test here would see it."""
    expected = CONTRACT[dotted][1]
    if not expected:
        return
    obj, _, _ = _resolve(dotted)
    params = inspect.signature(obj).parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return                                      # **kwargs accepts anything by name
    acceptable = {n for n, p in params.items()
                  if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    missing = sorted(set(expected) - acceptable)
    assert not missing, f"{dotted} no longer accepts these by keyword: {missing}"


@pytest.mark.parametrize("dotted", CONTRACT_IDS)
def test_no_parameter_the_application_omits_has_become_required(dotted):
    """The change that breaks a consumer without touching anything it references. Adding
    `reranker` with no default to `retrieve_and_pack` leaves every name in this file intact and
    makes every existing call a TypeError."""
    positional, keywords, _ = CONTRACT[dotted]
    passed = set(positional) | set(keywords)
    obj, _, _ = _resolve(dotted)
    required = []
    for name, p in inspect.signature(obj).parameters.items():
        if name in passed or name in ("self", "cls"):
            continue
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is inspect.Parameter.empty:
            required.append(name)
    assert not required, (
        f"{dotted} now requires {required}, which the application does not pass. "
        f"Give them defaults, or this is a breaking change that needs a major version.")


@pytest.mark.parametrize("dotted", CONTRACT_IDS)
def test_the_return_annotation_has_not_changed(dotted):
    """Partial by construction: six of the fifteen have no annotation, and this proves nothing
    about the keys of a returned dict. Kept for the nine it does cover -- `extract` quietly
    returning a generator instead of a list is a real and cheap thing to catch. The full check is
    running the application's own tests against the built wheel."""
    expected = CONTRACT[dotted][2]
    obj, _, _ = _resolve(dotted)
    actual = _annotation_name(inspect.signature(obj).return_annotation)
    if expected is None:
        return                                      # unannotated at the freeze; nothing to compare
    assert actual == expected, f"{dotted} returned {expected} at the freeze and now returns {actual}"


def test_the_frozen_set_matches_the_modules_that_ship():
    """Every module in the contract has to be inside the wheel, or the promise is unkeepable."""
    from pathlib import Path
    engine = Path(__file__).resolve().parents[1] / "service"
    for dotted in CONTRACT_IDS:
        module = dotted.rsplit(".", 1)[0]
        assert (engine / f"{module.split('.', 1)[1]}.py").exists(), \
            f"{module} is in the delivery contract but not in service/"
