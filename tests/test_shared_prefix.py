"""Message layout that lets a KV cache do its job.

Analysing one document runs four passes with four different task prompts. The default layout puts
those task rules AHEAD of the document in the system turn, so consecutive requests share almost no
prefix and the document is re-prefilled every pass. On a CPU box that dominates: GigaChat3.1's chat
template alone is 1096 tokens (measured) and a contract is another 1000-2000.

Measured 2026-08-05, four passes over one contract through llama-server with cache_prompt:
    four task-specific system turns   254.5 s
    one shared system turn            124.4 s   (-51%)

Off by default: moving instructions between roles can change how well a model obeys them, and the
in-process backend has no prefix cache, so there it would be cost without benefit.
"""
import os

import pytest

from service.llm import DEFAULT_CONTEXT_LEAD, SHARED_SYSTEM, _messages


@pytest.fixture(autouse=True)
def _clean_env():
    old = os.environ.pop("RAG_SHARED_PREFIX", None)
    yield
    if old is None:
        os.environ.pop("RAG_SHARED_PREFIX", None)
    else:
        os.environ["RAG_SHARED_PREFIX"] = old


TASK_A = "Найди риски."
TASK_B = "Извлеки поля."
DOC = "1. Предметом договора является поставка. 2. Стоимость 250000 рублей."


def test_the_default_layout_is_unchanged():
    m = _messages(TASK_A, DOC, "Перечисли.")
    assert m[0]["role"] == "system" and m[0]["content"].startswith(TASK_A)
    assert DEFAULT_CONTEXT_LEAD in m[0]["content"] and DOC in m[0]["content"]
    assert m[1] == {"role": "user", "content": "Перечисли."}


def test_the_default_layout_makes_two_tasks_diverge_before_the_document():
    """This is the cost being fixed, stated as a test rather than as a claim."""
    a = _messages(TASK_A, DOC, "q")[0]["content"]
    b = _messages(TASK_B, DOC, "q")[0]["content"]
    common = os.path.commonprefix([a, b])
    assert DOC not in common, "the document is already shared; there would be nothing to fix"


def test_sharing_puts_the_document_inside_the_common_prefix():
    os.environ["RAG_SHARED_PREFIX"] = "1"
    a = _messages(TASK_A, DOC, "q")[0]["content"]
    b = _messages(TASK_B, DOC, "q")[0]["content"]
    assert a == b, "the system turn must be identical across tasks, or the cache cannot hit"
    assert DOC in a


def test_the_task_still_reaches_the_model_just_in_the_user_turn():
    """Same information, different role. Losing it would be a silent quality regression."""
    os.environ["RAG_SHARED_PREFIX"] = "1"
    m = _messages(TASK_A, DOC, "Перечисли.")
    assert m[0]["content"].startswith(SHARED_SYSTEM)
    assert TASK_A in m[1]["content"] and "Перечисли." in m[1]["content"]


def test_nothing_is_dropped_in_either_layout():
    for flag in ("", "1"):
        if flag:
            os.environ["RAG_SHARED_PREFIX"] = flag
        else:
            os.environ.pop("RAG_SHARED_PREFIX", None)
        joined = " ".join(x["content"] for x in _messages(TASK_A, DOC, "Перечисли."))
        for must in (TASK_A, DOC, "Перечисли."):
            assert must in joined, f"flag={flag!r}: потеряно {must!r}"


def test_an_empty_context_still_yields_two_turns():
    os.environ["RAG_SHARED_PREFIX"] = "1"
    m = _messages(TASK_A, "", "Перечисли.")
    assert len(m) == 2 and m[0]["content"] == SHARED_SYSTEM
    assert TASK_A in m[1]["content"]


def test_a_tenant_context_lead_still_applies_when_sharing():
    os.environ["RAG_SHARED_PREFIX"] = "1"
    m = _messages(TASK_A, DOC, "q", "Контекст из базы клуба:")
    assert "базы клуба" in m[0]["content"]
