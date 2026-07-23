"""Render a legal risk-analysis report (HTML) from the live pipeline output JSON, for a demo
screenshot. Faithful to the real output — no invented content. Run:
  DEMO_OUT=spike/legal_demo/demo_out_7b.json python -m spike.legal_demo.make_report
Then screenshot report.html via headless Chrome."""
import html
import json
import os

SRC = os.getenv("DEMO_OUT", "spike/legal_demo/demo_out_7b.json")
OUT = os.getenv("REPORT_OUT", "spike/legal_demo/report.html")

_FIELD_RU = {"тип_договора": "Тип договора", "стороны": "Стороны", "предмет": "Предмет",
             "сумма": "Сумма", "срок": "Срок", "ответственность": "Ответственность",
             "обеспечение": "Обеспечение", "расторжение": "Расторжение"}


def _val(v):
    if v is None:
        return '<span class="empty">— не указано —</span>'
    if isinstance(v, dict):
        return "<br>".join(f"<b>{html.escape(str(k))}:</b> {_val(x)}" for k, x in v.items())
    if isinstance(v, list):
        return "<br>".join(_val(x) for x in v)
    return html.escape(str(v))


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    card = d.get("card") or {}
    risks = d.get("risks") or {}
    review = d.get("review") or {}
    flags = risks.get("flags") or []
    missing = risks.get("missing_protections") or []
    broken = review.get("broken_references") or []
    issues = review.get("issues") or []
    # de-duplicate issues (small models repeat) while preserving order
    seen = set()
    issues = [x for x in issues if not (x in seen or seen.add(x))]

    card_rows = "".join(
        f'<tr><td class="k">{_FIELD_RU.get(k, k)}</td><td>{_val(card.get(k))}</td></tr>'
        for k in _FIELD_RU if k in card)
    flag_items = "".join(f"<li>{html.escape(str(f))}</li>" for f in flags) or "<li class='empty'>—</li>"
    miss_chips = "".join(f'<span class="chip">{html.escape(str(m))}</span>' for m in missing) or "—"
    broken_chips = "".join(f'<span class="chip bad">п. {html.escape(str(b))}</span>' for b in broken) or '<span class="ok">не найдено</span>'
    issue_items = "".join(f"<li>{html.escape(str(i))}</li>" for i in issues) or "<li class='empty'>—</li>"

    doc = d.get("source", "—")
    pages = d.get("pages", "—")

    tpl = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><style>
    :root{{--navy:#14243f;--ink:#1f2833;--slate:#5c6b7f;--gold:#b0894f;--mist:#f5f7fa;--line:#e3e8ef;
      --red:#b23b3b;--amber:#b0894f;--green:#3f7d54;}}
    *{{box-sizing:border-box;margin:0;padding:0;}} body{{font-family:"Segoe UI",Arial,sans-serif;color:var(--ink);background:#eef1f5;}}
    .page{{width:1360px;margin:0 auto;background:#fff;}}
    .top{{background:linear-gradient(135deg,#14243f,#0c1626);color:#fff;padding:26px 40px;display:flex;justify-content:space-between;align-items:flex-end;}}
    .top h1{{font-family:Georgia,serif;font-size:26px;font-weight:700;}}
    .top .doc{{color:#c6d2e2;font-size:15px;margin-top:6px;}}
    .top .badge{{color:var(--gold);font-size:12px;letter-spacing:.14em;text-transform:uppercase;font-weight:700;}}
    .grid{{display:grid;grid-template-columns:1fr 1.15fr;gap:0;}}
    .col{{padding:28px 34px;}} .col.left{{border-right:1px solid var(--line);}}
    h2{{font-family:Georgia,serif;color:var(--navy);font-size:19px;margin:0 0 14px;padding-bottom:8px;border-bottom:2px solid var(--gold);}}
    h2 .sub{{font-family:"Segoe UI";font-size:12px;color:var(--slate);font-weight:400;letter-spacing:0;}}
    table{{border-collapse:collapse;width:100%;font-size:14.5px;}} td{{padding:8px 6px;border-bottom:1px solid var(--line);vertical-align:top;}}
    td.k{{color:var(--slate);width:150px;font-weight:600;}} .empty{{color:#b23b3b;font-style:italic;}}
    .block{{margin-bottom:26px;}}
    ul{{list-style:none;}} .risks li{{font-size:14.5px;line-height:1.4;padding:9px 0 9px 26px;position:relative;border-bottom:1px solid var(--line);}}
    .risks li::before{{content:"!";position:absolute;left:0;top:9px;width:17px;height:17px;background:var(--red);color:#fff;
      border-radius:50%;font-size:12px;font-weight:700;text-align:center;line-height:17px;}}
    .chip{{display:inline-block;background:#faf3e8;border:1px solid var(--gold);color:#7a5c2a;border-radius:14px;padding:4px 12px;margin:0 6px 8px 0;font-size:13px;}}
    .chip.bad{{background:#fbecec;border-color:var(--red);color:var(--red);}}
    .issues li{{font-size:13.5px;line-height:1.4;padding:8px 0 8px 22px;position:relative;color:#4a5566;border-bottom:1px solid var(--line);}}
    .issues li::before{{content:"\\2696";position:absolute;left:0;top:7px;color:var(--slate);}}
    .ok{{color:var(--green);font-weight:600;}}
    .foot{{background:var(--mist);padding:16px 40px;font-size:12.5px;color:var(--slate);border-top:1px solid var(--line);}}
    .tag{{display:inline-block;background:#eaeef3;color:var(--slate);border-radius:4px;padding:2px 8px;font-size:11px;margin-left:8px;}}
    </style></head><body><div class="page">
      <div class="top"><div><div class="badge">Анализ договора · авто</div><h1>Отчёт по рискам и условиям</h1>
        <div class="doc">Документ: <b>{html.escape(str(doc))}</b> · страниц: {pages}</div></div>
        <div class="badge">на вашем сервере</div></div>
      <div class="grid">
        <div class="col left">
          <h2>Карточка договора</h2>
          <table>{card_rows}</table>
        </div>
        <div class="col">
          <div class="block risks"><h2>Выявленные риски <span class="sub">— требуют внимания юриста</span></h2><ul>{flag_items}</ul></div>
          <div class="block"><h2>Отсутствующие защитные оговорки <span class="sub">— детерминированная проверка</span></h2>{miss_chips}</div>
          <div class="block"><h2>Проверка документа</h2>
            <div style="font-size:13.5px;margin-bottom:8px;">Битые перекрёстные ссылки: {broken_chips}</div>
            <ul class="issues">{issue_items}</ul></div>
        </div>
      </div>
      <div class="foot">Все выводы сопровождаются ссылками на источник (документ, страница/пункт). Отчёт — поддержка юриста, не заменяет его решение. Обработка выполнена локально, без передачи данных наружу.<span class="tag">demo</span></div>
    </div></body></html>"""
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(tpl)
    print("wrote", OUT, "from", SRC)


if __name__ == "__main__":
    main()
