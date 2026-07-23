"""Grounded document drafting (P2.7).

Fill a template (a contract / addendum / protocol of disagreement / claim skeleton) using ONLY the
supplied source material, marking gaps explicitly rather than inventing facts, and keeping source
references. stream_fn is injected (backend-agnostic, testable). The result is always a draft for a
lawyer to finalise — never a filed document.
"""
from typing import Callable

_SYS = ("Ты юридический ассистент. Составь проект документа СТРОГО по шаблону и ТОЛЬКО на основе "
        "предоставленных материалов. Не выдумывай факты: где данных не хватает, ставь пометку "
        "«[требует уточнения]». Где уместно, указывай источник. Это проект для проверки юристом.")


def draft_from_template(stream_fn: Callable, template: str, context: str, *,
                        instructions: str = "", max_tokens: int = 1200) -> str:
    """template: the document skeleton / what to produce; context: source materials. Returns the
    drafted text (a draft, gaps flagged '[требует уточнения]')."""
    task = "Составь проект по шаблону:\n" + (template or "")
    if instructions:
        task += "\n\nДополнительно: " + instructions
    return "".join(stream_fn(_SYS, context or "", task, max_tokens)).strip()
