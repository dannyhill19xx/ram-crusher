"""Document review / error-finding (P2.8).

Two layers:
- DETERMINISTIC: broken internal cross-references — a document that cites "п. 5.2" which is never
  defined is a concrete, model-free error worth catching every time.
- LLM: broader issues (contradictions in dates/amounts/names, missing mandatory sections), one per
  line, from the injected stream_fn.

review_document() returns both, so a lawyer gets a hard list plus model suggestions.
"""
import re
from typing import Callable, List

# references like "п. 5.2", "пункт 7", "подпункт 3.1.2"
_REF = re.compile(r"(?:п\.?|пункт[а-я]*|подпункт[а-я]*)\s*№?\s*(\d+(?:\.\d+)*)", re.I)
# clause definitions at line start: "5.2. ..." or "5.2) ..."
_DEF = re.compile(r"(?m)^\s*(\d+(?:\.\d+)*)\s*[.)]\s")


def _key(s: str):
    return [int(x) for x in s.split(".")]


def broken_references(text: str) -> List[str]:
    """Clause numbers referenced in the text but never defined as a clause heading."""
    referenced = set(_REF.findall(text or ""))
    defined = set(_DEF.findall(text or ""))
    return sorted(referenced - defined, key=_key)


_SYS = ("Ты юридический ассистент. Найди в проекте документа ошибки и нестыковки: противоречия в "
        "датах, суммах, наименованиях; неверные перекрёстные ссылки; отсутствующие обязательные "
        "разделы. Каждая проблема — с одной строки, по возможности с указанием места. Только по тексту.")


def review_issues(stream_fn: Callable, text: str, max_tokens: int = 400) -> List[str]:
    out = "".join(stream_fn(_SYS, text, "Перечисли ошибки и нестыковки, по одной на строку.", max_tokens))
    issues = []
    for line in out.splitlines():
        line = line.strip(" \t-–—•*").strip()
        if len(line) > 4:
            issues.append(line)
    return issues


def review_document(stream_fn: Callable, text: str, max_tokens: int = 400) -> dict:
    """{"broken_references": [...deterministic...], "issues": [...model...]}."""
    return {"broken_references": broken_references(text),
            "issues": review_issues(stream_fn, text, max_tokens)}
