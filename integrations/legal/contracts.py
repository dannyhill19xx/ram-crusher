"""Contract analysis (P1.4–P1.6, transactional legal).

- CONTRACT_FIELDS: the schema extracted from any contract (service.extract does the LLM work).
- build_card(): organise extracted fields into a contract card.
- missing_protections(): DETERMINISTIC check for absent protective clauses (no model needed) — the
  backbone of risk analysis, so a real gap is caught even if the model misses it.
- risk_flags()/risk_scan(): LLM-flagged risky clauses + the deterministic missing-clause list.

stream_fn is injected everywhere (backend-agnostic, testable).
"""
import os
import re
from typing import Callable, List

from service.extract import extract_fields

CONTRACT_FIELDS = {
    "тип_договора": "вид договора (поставка, аренда, кредит, залог, поручительство, лизинг, страхование и т.п.)",
    "стороны": "стороны договора",
    "предмет": "предмет договора",
    "сумма": "цена или сумма договора",
    "срок": "срок действия или срок исполнения",
    "ответственность": "штрафы, неустойки, пени и иная ответственность",
    "обеспечение": "залог, поручительство, гарантия и иное обеспечение",
    "расторжение": "основания и порядок расторжения",
}

# clause -> keyword stems that indicate the clause is present (lower-cased substring match).
PROTECTIVE_CLAUSES = {
    "ответственность сторон": ["ответственност", "неустойк", "штраф", "пени"],
    "форс-мажор": ["форс-мажор", "непреодолимой силы"],
    "применимое право": ["применимое право", "регулируется законодательством", "применяется право"],
    "порядок разрешения споров": ["разрешение споров", "подсудност", "арбитраж", "претензионн"],
    "конфиденциальность": ["конфиденциальн", "коммерческая тайна"],
}


def missing_protections(text: str) -> List[str]:
    """Protective clauses NOT found in the contract text (deterministic, model-free)."""
    low = (text or "").lower()
    return [clause for clause, kws in PROTECTIVE_CLAUSES.items()
            if not any(k in low for k in kws)]


def extract_contract(stream_fn: Callable, text: str, max_tokens: int = 600) -> dict:
    return extract_fields(stream_fn, text, CONTRACT_FIELDS, max_tokens=max_tokens)


def build_card(fields: dict, source: str = None) -> dict:
    """A contract card = the extracted fields plus provenance, with a stable key set."""
    card = {k: fields.get(k) for k in CONTRACT_FIELDS}
    card["source"] = source
    return card


_RISK_WHAT = ("Ты юридический ассистент. Найди в договоре РИСКОВЫЕ для нашей стороны условия. Для "
              "КАЖДОГО укажи, в чью пользу перекос и чем он грозит нашей стороне — НЕ пересказывай "
              "условие нейтрально, формулируй именно РИСК. Особо отмечай: АСИММЕТРИЮ (одна сторона "
              "защищена/ограничена, другая — нет), НЕОГРАНИЧЕННУЮ ответственность нашей стороны, "
              "односторонние права контрагента (изменение цены, отказ от договора), автопролонгацию, "
              "широкие основания расторжения, невыгодное обеспечение. Только из текста, без "
              "домыслов. Отвечай на русском языке.")

# HOW the clause is cited, split from WHAT to look for, because the right wording is a property of
# the MODEL and the two must be switchable together with it.
#
# "Каждый риск — одной строкой, с указанием пункта" is prose, and models read it differently.
# Measured 2026-08-03 on three real contracts, scored by the shipping citation verifier:
#
#   model              prose prompt   explicit prompt
#   Qwen2.5-7B          9/9 (100%)      5/7 ( 71%)
#   GigaChat3.1 Q4      0/15 (  0%)     9/9 (100%)
#   GigaChat3.1 IQ3_M      --          22/24 ( 92%)
#
# Qwen reads "с указанием пункта" as the contract's clause. GigaChat reads it as "number your
# list", and its numbers were its own 1,2,3,4 while the wording came from clauses 4, 10, 5, 9 --
# four confident, wrong citations. Saying so explicitly took it from 0 to 100%, and cost Qwen 29
# points, so a single shared wording cannot serve both.
#
# LEGAL_RISK_PROMPT=explicit selects the second. Default stays prose: that is what the shipped
# model wants, and a default that quietly degrades the current configuration is not a default.
_RISK_CITE_PROSE = (" Каждый риск — одной строкой, с указанием пункта.")
_RISK_CITE_EXPLICIT = (
    "\n\nФОРМАТ КАЖДОЙ СТРОКИ, строго:\n"
    "п. <НОМЕР ПУНКТА ДОГОВОРА> — <чем это грозит нашей стороне>\n\n"
    "НОМЕР — это номер пункта, под которым условие напечатано В ДОГОВОРЕ. "
    "Это НЕ порядковый номер строки твоего ответа. "
    "Если условие напечатано в договоре под номером 8, пиши «п. 8», даже если это первая "
    "строка твоего ответа. Не нумеруй свой список подряд 1, 2, 3.")


def _risk_system() -> str:
    """Read at CALL time, not import time, so a test or an operator can switch models and prompt
    together without reimporting the module."""
    style = os.getenv("LEGAL_RISK_PROMPT", "prose").strip().lower()
    return _RISK_WHAT + (_RISK_CITE_EXPLICIT if style == "explicit" else _RISK_CITE_PROSE)


_RISK_SYS = _RISK_WHAT + _RISK_CITE_PROSE          # kept: imported by tests and the measurements


def risk_flags(stream_fn: Callable, text: str, max_tokens: int = 400) -> List[str]:
    out = "".join(stream_fn(_risk_system(), text,
                            "Перечисли рисковые условия, по одному на строку.", max_tokens))
    flags = []
    for line in out.splitlines():
        line = line.strip(" \t-–—•*").strip()
        if len(line) > 4:
            flags.append(line)
    return flags


def risk_scan(stream_fn: Callable, text: str, max_tokens: int = 400) -> dict:
    """Full risk view: model-flagged risky clauses + deterministic missing protective clauses."""
    return {"flags": risk_flags(stream_fn, text, max_tokens),
            "missing_protections": missing_protections(text)}
