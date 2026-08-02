"""Export a legal analysis result to a .docx (python-docx) — for lawyers who want a Word file, not
just print-to-PDF. Faithful to the pipeline output; python-docx imported lazily."""
import io
import re
from typing import List, Tuple

_FIELDS = [("тип_договора", "Тип договора"), ("стороны", "Стороны"), ("предмет", "Предмет"),
           ("сумма", "Сумма"), ("срок", "Срок"), ("ответственность", "Ответственность"),
           ("обеспечение", "Обеспечение"), ("расторжение", "Расторжение")]

# XML 1.0's Char production, spelled out as ranges and compiled to a NEGATED class, so the pattern
# is the specification rather than a list of characters someone once hit in production. Everything
# outside it — C0 controls other than TAB/LF/CR, the surrogate block, and the non-characters
# U+FFFE/U+FFFF — is what lxml refuses with "All strings must be XML compatible". Verified against
# this python-docx build on 2026-08-01 by writing every codepoint in 0x00–0xFF plus the range
# boundaries: the rejected set is exactly this complement, no more (0x7F and the C1 block are legal
# XML 1.0 and pass through untouched) and no less.
_XML_CHAR_RANGES = ((0x09, 0x09), (0x0A, 0x0A), (0x0D, 0x0D), (0x20, 0xD7FF),
                    (0xE000, 0xFFFD), (0x10000, 0x10FFFF))
_XML_ILLEGAL = re.compile("[^%s]" % "".join(f"{chr(lo)}-{chr(hi)}" if lo != hi else chr(lo)
                                            for lo, hi in _XML_CHAR_RANGES))

REPLACEMENT = "�"      # U+FFFD: "a character was here that could not be represented"

ALTERED_NOTE = (
    f"Внимание: в тексте есть символы-заместители «{REPLACEMENT}». В этих позициях исходный "
    "документ содержал символы, которые нельзя записать в DOCX (управляющие коды — как правило, "
    "файл в кодировке UTF-16, прочитанный как UTF-8). Цитата здесь отличается от источника — "
    "сверьтесь с оригиналом документа, прежде чем на неё опираться.")


def xml_safe(text) -> Tuple[str, int]:
    """`(text, n_replaced)` with every XML-illegal codepoint turned into U+FFFD.

    Replace rather than delete, and mark the document rather than say nothing. Deleting is the
    tempting default and it is the wrong one here: this product sells VERBATIM quotations carrying
    page citations, and a lawyer pastes those into filings. A dropped character silently shortens
    a quotation, and a quotation that is quietly not what the archive holds is worse than an export
    that failed loudly. U+FFFD preserves the length, marks the exact position, and — together with
    `ALTERED_NOTE`, which the builders below add whenever one appears — says inside the document
    itself that this passage is not verbatim.

    This never raises. An export must not be able to fail on document content: a single NUL out of
    an ordinary UTF-16 .txt used to 500 the SHARED team buffer permanently, with nothing in the UI
    to say which of N collected wordings was at fault.
    """
    s = "" if text is None else str(text)
    return _XML_ILLEGAL.subn(REPLACEMENT, s)


class _Text:
    """Every string on its way into the XML goes through one instance of this, so a new heading or
    paragraph cannot forget to be sanitised. Also notices replacement characters that arrived
    already in the text — `service.documents.extract_txt` reads with `errors="replace"` and
    `FormulationBuffer.add` cleans on entry, so by the time a wording reaches the export the mark
    may predate it. The warning is about the text differing from the source, not about who did it.
    """

    def __init__(self):
        self.replaced = 0
        self.marked = False

    def __call__(self, value) -> str:
        clean, n = xml_safe(value)
        self.replaced += n
        self.marked = self.marked or REPLACEMENT in clean
        return clean


def _warn_before(paragraph) -> None:
    """Put ALTERED_NOTE above `paragraph`, in bold. At the top of the document rather than at the
    bottom: a caveat about the fidelity of the quotations has to be read before them."""
    holder = paragraph.insert_paragraph_before()
    holder.add_run(ALTERED_NOTE).bold = True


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
    s = _Text()
    d = Document()
    d.add_heading(s("Отчёт по рискам и условиям"), level=0)
    head = d.add_paragraph(s(f"Документ: {result.get('source', '—')} · "
                             f"страниц: {result.get('pages', '—')}"))

    card = result.get("card") or {}
    d.add_heading("Карточка договора", level=1)
    for key, label in _FIELDS:
        if key in card:
            d.add_paragraph(s(f"{label}: {_flat(card.get(key))}"))

    risks = result.get("risks") or {}
    d.add_heading("Выявленные риски", level=1)
    for f in (risks.get("flags") or []) or ["—"]:
        d.add_paragraph(s(f), style="List Bullet")
    d.add_heading("Отсутствующие защитные оговорки", level=1)
    d.add_paragraph(s(", ".join(risks.get("missing_protections") or []) or "—"))

    review = result.get("review") or {}
    d.add_heading("Проверка документа", level=1)
    br = review.get("broken_references") or []
    d.add_paragraph(s("Битые перекрёстные ссылки: "
                      + (", ".join(f"п. {b}" for b in br) or "не найдено")))
    for i in _dedup(review.get("issues")):
        d.add_paragraph(s(i), style="List Bullet")

    if (result.get("summary") or "").strip():
        d.add_heading("Выжимка по документу", level=1)
        # The warning has to travel WITH the document. The exported .docx outlives the screen it
        # was generated from and gets forwarded, so a summary cut off by the model's token ceiling
        # would otherwise arrive somewhere else looking complete.
        if result.get("summary_truncated"):
            d.add_paragraph(s("Выжимка оборвана: достигнут предел длины ответа модели. Ниже "
                              "приведено не всё содержание документа — сверьтесь с оригиналом."))
        d.add_paragraph(s(result["summary"]))

    d.add_paragraph("")
    d.add_paragraph("Отчёт — поддержка юриста; итоговое решение принимает юрист. "
                    "Все выводы со ссылками на источник. Обработано локально, без передачи данных наружу.")
    if s.marked:
        _warn_before(head)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def build_draft_docx(title: str, body: str) -> bytes:
    """A draft assembled from collected formulations. Separate from build_docx, which renders the
    risk report: the two documents share nothing but the library, and merging them behind a flag
    would make both harder to change."""
    from docx import Document                            # lazy: only when exporting

    s = _Text()
    d = Document()
    d.add_heading(s(title), level=0)
    marker = d.add_paragraph("Проект. Требует проверки юристом.")
    for block in (body or "").split("\n\n"):
        if block.strip():
            d.add_paragraph(s(block.strip()))
    if s.marked:
        _warn_before(marker)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
