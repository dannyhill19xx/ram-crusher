"""The clause-citation wording belongs to the MODEL, not to the app.

"Каждый риск — одной строкой, с указанием пункта" is prose, and models read it differently.
Measured 2026-08-03 on three real contracts, scored by the shipping citation verifier:

    model              prose        explicit
    Qwen2.5-7B          9/9 (100%)   5/7 ( 71%)
    GigaChat3.1 Q4      0/15 (  0%)  9/9 (100%)
    GigaChat3.1 IQ3_M      --       22/24 ( 92%)

Qwen reads it as the contract's clause; GigaChat read it as "number your list" and produced four
confident, wrong citations. One shared wording cannot serve both, so the style is selectable --
and the default must stay the one the SHIPPED model wants.
"""
import os

import pytest

from integrations.legal.contracts import _RISK_SYS, _risk_system, risk_flags


@pytest.fixture(autouse=True)
def _clean_env():
    old = os.environ.pop("LEGAL_RISK_PROMPT", None)
    yield
    if old is None:
        os.environ.pop("LEGAL_RISK_PROMPT", None)
    else:
        os.environ["LEGAL_RISK_PROMPT"] = old


def test_the_default_is_the_prose_style_the_shipped_model_wants():
    """A default that quietly costs the current configuration 29 points is not a default."""
    assert _risk_system() == _RISK_SYS
    assert "с указанием пункта" in _risk_system()
    assert "НЕ порядковый номер" not in _risk_system()


def test_explicit_style_says_the_number_comes_from_the_contract():
    os.environ["LEGAL_RISK_PROMPT"] = "explicit"
    s = _risk_system()
    assert "НОМЕР ПУНКТА ДОГОВОРА" in s
    assert "НЕ порядковый номер строки твоего ответа" in s, (
        "the one sentence that took GigaChat from 0 to 100% is missing")


def test_both_styles_keep_what_to_look_for():
    """Only the citation wording is switched; the risk criteria are not up for negotiation."""
    for style in ("prose", "explicit"):
        os.environ["LEGAL_RISK_PROMPT"] = style
        s = _risk_system()
        for must in ("АСИММЕТРИЮ", "НЕОГРАНИЧЕННУЮ", "автопролонгацию", "без домыслов"):
            assert must in s, f"{style}: потеряно «{must}»"


def test_an_unknown_value_falls_back_to_prose_rather_than_breaking():
    os.environ["LEGAL_RISK_PROMPT"] = "нечто"
    assert _risk_system() == _RISK_SYS


def test_the_style_is_read_per_call_not_frozen_at_import():
    """An operator switches model and prompt together; a value frozen at import would silently
    keep the wrong one."""
    os.environ["LEGAL_RISK_PROMPT"] = "explicit"
    first = _risk_system()
    os.environ["LEGAL_RISK_PROMPT"] = "prose"
    assert _risk_system() != first


def test_risk_flags_actually_sends_the_selected_style():
    seen = {}

    def fake(system, context, question, max_tokens):
        seen["system"] = system
        yield "п. 4 — риск"

    os.environ["LEGAL_RISK_PROMPT"] = "explicit"
    risk_flags(fake, "1. Условие.")
    assert "НЕ порядковый номер" in seen["system"], (
        "the selected style never reached the model")
