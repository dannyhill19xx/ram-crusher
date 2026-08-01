"""Export a legal analysis result to a .docx (python-docx) — for lawyers who want a Word file, not
just print-to-PDF. Faithful to the pipeline output; python-docx imported lazily."""
import io
from typing import List

_FIELDS = [("тип_договора", "Тип договора"), ("стороны", "Стороны"), ("предмет", "Предмет"),
           ("сумма", "Сумма"), ("срок", "Срок"), ("ответственность", "Ответственность"),
           ("обеспечение", "Обеспечение"), ("расторжение", "Расторжение")]


def _flat(v) -> str:
    if v is None:
        return "— не указано —"
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_flat(x)}" for k, x in v.items())
    if isinstance(v, list):
        return "; ".join(_flat(x) for x in v)
    return str(v)


def _dedup(seq) -> List:
    seen, out = set(), []
    for x in seq or []:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def build_docx(result: dict) -> bytes:
    from docx import Document                          # lazy: only when exporting
    d = Document()
    d.add_heading("Отчёт по рискам и условиям", level=0)
    d.add_paragraph(f"Документ: {result.get('source', '—')} · страниц: {result.get('pages', '—')}")

    card = result.get("card") or {}
    d.add_heading("Карточка договора", level=1)
    for key, label in _FIELDS:
        if key in card:
            d.add_paragraph(f"{label}: {_flat(card.get(key))}")

    risks = result.get("risks") or {}
    d.add_heading("Выявленные риски", level=1)
    for f in (risks.get("flags") or []) or ["—"]:
        d.add_paragraph(str(f), style="List Bullet")
    d.add_heading("Отсутствующие защитные оговорки", level=1)
    d.add_paragraph(", ".join(risks.get("missing_protections") or []) or "—")

    review = result.get("review") or {}
    d.add_heading("Проверка документа", level=1)
    br = review.get("broken_references") or []
    d.add_paragraph("Битые перекрёстные ссылки: " + (", ".join(f"п. {b}" for b in br) or "не найдено"))
    for i in _dedup(review.get("issues")):
        d.add_paragraph(str(i), style="List Bullet")

    if (result.get("summary") or "").strip():
        d.add_heading("Выжимка по документу", level=1)
        d.add_paragraph(result["summary"])

    d.add_paragraph("")
    d.add_paragraph("Отчёт — поддержка юриста; итоговое решение принимает юрист. "
                    "Все выводы со ссылками на источник. Обработано локально, без передачи данных наружу.")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def build_draft_docx(title: str, body: str) -> bytes:
    """A draft assembled from collected formulations. Separate from build_docx, which renders the
    risk report: the two documents share nothing but the library, and merging them behind a flag
    would make both harder to change."""
    from docx import Document                            # lazy: only when exporting

    d = Document()
    d.add_heading(title, level=0)
    d.add_paragraph("Проект. Требует проверки юристом.")
    for block in (body or "").split("\n\n"):
        if block.strip():
            d.add_paragraph(block.strip())
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
