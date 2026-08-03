"""Render a legal risk-analysis report (self-contained HTML) from an analyze_document result.
Faithful to the pipeline output — no invented content. Pure function (testable); the CLI writes it
to disk and headless Chrome turns it into a screenshot/PDF."""
import html
import re
from typing import Optional

from integrations.legal.citation import _CLAUSE_LEAD, verified_clause

# The only Markdown the summary prompt provokes: bold section headings. Non-greedy and
# single-line so a stray pair of asterisks cannot swallow the rest of the summary.
_BOLD = re.compile(r"\*\*(.+?)\*\*")

# A risk line opens with the clause it refers to, because _RISK_SYS asks for one ("с указанием
# пункта"). Rendered as a bare "6." it read as a LIST INDEX, so a report showing clauses 6, 8 and 9
# looked like a numbered list with items 1-5 and 7 missing -- a user asked what the numbers meant.
# The pattern and the verification live together in citation.py so the renderer cannot recognise a
# citation the verifier would not.


def _risk_item(line: str, clause=None) -> str:
    """One risk. The clause chip appears ONLY for a citation that was VERIFIED against the
    document at analysis time (`clause` is that verified number, or None).

    Parsing the number out of the line here is what produced the defect this replaces: measured
    2026-08-03, GigaChat3.1 numbered its own output list 1-4 while the wording came from clauses
    4, 10, 5 and 9, and the renderer turned those list indices into four confident, wrong
    citations. A renderer cannot tell the two apart -- only the document can -- so it no longer
    tries. An unverified line keeps its text exactly as written, minus the chip.
    """
    if clause is None:
        return f"<li>{html.escape(line)}</li>"
    m = _CLAUSE_LEAD.match(line)
    rest = line[m.end():] if m else line
    return (f'<li><span class="cl">п. {html.escape(str(clause))}</span>'
            f'{html.escape(rest)}</li>')

_FIELD_RU = {"тип_договора": "Тип договора", "стороны": "Стороны", "предмет": "Предмет",
             "сумма": "Сумма", "срок": "Срок", "ответственность": "Ответственность",
             "обеспечение": "Обеспечение", "расторжение": "Расторжение"}


def _val(v) -> str:
    if v is None:
        return '<span class="empty">— не указано —</span>'
    if isinstance(v, dict):
        return "<br>".join(f"<b>{html.escape(str(k))}:</b> {_val(x)}" for k, x in v.items())
    if isinstance(v, list):
        return "<br>".join(_val(x) for x in v)
    return html.escape(str(v))


def _dedup(seq):
    seen, out = set(), []
    for x in seq or []:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def render_report(d: dict, *, show_summary: bool = True, docx_url: str = None) -> str:
    """analyze_document result (+ optional 'review') -> HTML string. `docx_url`, if given, adds a
    'Скачать DOCX' button to the toolbar."""
    card = d.get("card") or {}
    risks = d.get("risks") or {}
    review = d.get("review") or {}
    flags = risks.get("flags") or []
    missing = risks.get("missing_protections") or []
    broken = review.get("broken_references") or []
    issues = _dedup(review.get("issues") or [])
    summary = (d.get("summary") or "").strip()

    card_rows = "".join(
        f'<tr><td class="k">{_FIELD_RU.get(k, k)}</td><td>{_val(card.get(k))}</td></tr>'
        for k in _FIELD_RU if k in card)
    # Keyed BY LINE TEXT, not by position: `_dedup` below drops repeats from `issues`, so a
    # positional list would slide and attach a verified clause to the wrong line -- reintroducing
    # the exact defect this verification exists to prevent.
    verified = risks.get("flag_clauses") or {}
    flag_items = "".join(_risk_item(str(f), verified.get(str(f))) for f in flags)         or "<li class='empty'>—</li>"
    miss_chips = "".join(f'<span class="chip">{html.escape(str(m))}</span>' for m in missing) or "—"
    broken_chips = ("".join(f'<span class="chip bad">п. {html.escape(str(b))}</span>' for b in broken)
                    or '<span class="ok">не найдено</span>')
    verified_issues = review.get("issue_clauses") or {}
    issue_items = "".join(_risk_item(str(i), verified_issues.get(str(i))) for i in issues)         or "<li class='empty'>—</li>"
    summary_html = ""
    if show_summary and summary:
        # ESCAPE FIRST, then re-introduce the only markup the model actually emits. The model
        # writes Markdown bold for its section headings ("**Стороны:**") and the page used to
        # print the asterisks verbatim. Converting on the ESCAPED string is safe: `_BOLD` matches
        # only literal asterisks, and anything the document itself contained is already inert.
        body = _BOLD.sub(r"<b>\1</b>", html.escape(summary)).replace("\n", "<br>")
        # A summary that stopped on its token ceiling ends mid-sentence -- measured: "...только с
        # согласия Заказчика.\n8. Зак". Rendering that as if it were the whole document's summary
        # is the same failure as a citation naming a clause the text does not contain, so it is
        # labelled rather than silently shown. `summary_truncated` is False unless the analysis
        # was given a token counter, so this never guesses.
        if d.get("summary_truncated"):
            body += ('<div class="cut">Выжимка оборвана: достигнут предел длины ответа модели. '
                     'Ниже приведено не всё содержание документа — сверьтесь с оригиналом.</div>')
        summary_html = f'<div class="col span"><h2>Выжимка по документу</h2><div class="sum">{body}</div></div>'

    doc = html.escape(str(d.get("source", "—")))
    pages = d.get("pages", "—")
    docx_btn = f'<a href="{html.escape(docx_url)}">Скачать DOCX</a>' if docx_url else ""
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><style>
    :root{{--navy:#14243f;--slate:#5c6b7f;--gold:#b0894f;--mist:#f5f7fa;--line:#e3e8ef;--red:#b23b3b;--green:#3f7d54;}}
    *{{box-sizing:border-box;margin:0;padding:0;}} body{{font-family:"Segoe UI",Arial,sans-serif;color:#1f2833;background:#eef1f5;}}
    .page{{width:1360px;margin:0 auto;background:#fff;}}
    .top{{background:linear-gradient(135deg,#14243f,#0c1626);color:#fff;padding:26px 40px;display:flex;justify-content:space-between;align-items:flex-end;}}
    .top h1{{font-family:Georgia,serif;font-size:26px;}} .top .doc{{color:#c6d2e2;font-size:15px;margin-top:6px;}}
    .top .badge{{color:var(--gold);font-size:12px;letter-spacing:.14em;text-transform:uppercase;font-weight:700;}}
    .grid{{display:grid;grid-template-columns:1fr 1.15fr;}} .col{{padding:26px 34px;}} .col.left{{border-right:1px solid var(--line);}}
    .col.span{{grid-column:1 / -1;border-top:1px solid var(--line);}}
    h2{{font-family:Georgia,serif;color:var(--navy);font-size:19px;margin:0 0 14px;padding-bottom:8px;border-bottom:2px solid var(--gold);}}
    h2 .sub{{font-family:"Segoe UI";font-size:12px;color:var(--slate);font-weight:400;}}
    table{{border-collapse:collapse;width:100%;font-size:14.5px;}} td{{padding:8px 6px;border-bottom:1px solid var(--line);vertical-align:top;}}
    td.k{{color:var(--slate);width:150px;font-weight:600;}} .empty{{color:var(--red);font-style:italic;}}
    .block{{margin-bottom:24px;}} ul{{list-style:none;}}
    .risks li{{font-size:14.5px;line-height:1.4;padding:9px 0 9px 26px;position:relative;border-bottom:1px solid var(--line);}}
    .risks li::before{{content:"!";position:absolute;left:0;top:9px;width:17px;height:17px;background:var(--red);color:#fff;border-radius:50%;font-size:12px;font-weight:700;text-align:center;line-height:17px;}}
    .chip{{display:inline-block;background:#faf3e8;border:1px solid var(--gold);color:#7a5c2a;border-radius:14px;padding:4px 12px;margin:0 6px 8px 0;font-size:13px;}}
    .chip.bad{{background:#fbecec;border-color:var(--red);color:var(--red);}}
    .issues li{{font-size:13.5px;line-height:1.4;padding:8px 0 8px 22px;position:relative;color:#4a5566;border-bottom:1px solid var(--line);}}
    .issues li::before{{content:"\\2696";position:absolute;left:0;top:7px;color:var(--slate);}}
    .ok{{color:var(--green);font-weight:600;}} .sum{{font-size:13.5px;line-height:1.5;color:#33404f;}}
    .cl{{display:inline-block;margin-right:8px;padding:1px 7px;border-radius:3px;
         background:#eef1f5;color:var(--navy,#14243f);font-weight:600;font-size:12px;}}
    .cut{{margin-top:10px;padding:8px 12px;border-left:3px solid var(--amber,#c98a2e);
          background:#fdf6e8;color:#7a5a17;font-size:12.5px;}}
    .foot{{background:var(--mist);padding:16px 40px;font-size:12.5px;color:var(--slate);border-top:1px solid var(--line);}}
    .tag{{display:inline-block;background:#eaeef3;color:var(--slate);border-radius:4px;padding:2px 8px;font-size:11px;margin-left:8px;}}
    .bar{{display:flex;justify-content:flex-end;gap:12px;padding:12px 34px;background:#fff;border-bottom:1px solid var(--line);}}
    .bar a,.bar button{{font:inherit;font-size:13px;text-decoration:none;color:var(--navy);border:1px solid var(--line);background:#fff;border-radius:6px;padding:7px 14px;cursor:pointer;}}
    .bar button{{background:var(--navy);color:#fff;border:0;}}
    @media print{{.bar,.tag{{display:none;}} .page{{width:auto;}} body{{background:#fff;}}}}
    </style></head><body><div class="page">
      <div class="top"><div><div class="badge">Анализ договора · авто</div><h1>Отчёт по рискам и условиям</h1>
        <div class="doc">Документ: <b>{doc}</b> · страниц: {pages}</div></div><div class="badge">на вашем сервере</div></div>
      <div class="bar"><a href="/">← Документы</a>{docx_btn}<button onclick="window.print()">Скачать PDF</button></div>
      <div class="grid">
        <div class="col left"><h2>Карточка договора</h2><table>{card_rows}</table></div>
        <div class="col">
          <div class="block risks"><h2>Выявленные риски <span class="sub">— требуют внимания юриста</span></h2><ul>{flag_items}</ul></div>
          <div class="block"><h2>Отсутствующие защитные оговорки <span class="sub">— детерминированная проверка</span></h2>{miss_chips}</div>
          <div class="block"><h2>Проверка документа</h2>
            <div style="font-size:13.5px;margin-bottom:8px;">Битые перекрёстные ссылки: {broken_chips}</div>
            <ul class="issues">{issue_items}</ul></div>
        </div>
        {summary_html}
      </div>
      <div class="foot">Все выводы сопровождаются ссылками на источник (документ, страница/пункт). Отчёт — поддержка юриста, не заменяет его решение. Обработка выполнена локально, без передачи данных наружу.<span class="tag">demo</span></div>
    </div></body></html>"""
