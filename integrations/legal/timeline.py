"""Obligations / deadlines timeline (P1.5). Pure logic: given dated events (payments, prolongations,
notices, expiries), parse Russian/ISO dates and produce a chronologically sorted timeline. Undated or
unparseable events sort last (never dropped) and are flagged, so nothing silently disappears."""
import re
from typing import List, Optional, Tuple

_MONTHS = {"янв": 1, "фев": 2, "мар": 3, "апр": 4, "мая": 5, "май": 5, "июн": 6, "июл": 7,
           "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12}
_FAR = (9999, 99, 99)


def parse_date(s: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """Return (year, month, day) or None. Handles dd.mm.yyyy, dd.mm.yy, yyyy-mm-dd, and
    'd месяца yyyy' (Russian month name)."""
    if not s:
        return None
    s = s.strip()
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", s)             # ISO
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"\b(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})\b", s)  # dd.mm.yyyy / dd.mm.yy
    if m:
        y = int(m.group(3))
        y += 2000 if y < 100 else 0
        return (y, int(m.group(2)), int(m.group(1)))
    m = re.search(r"\b(\d{1,2})\s+([а-яё]+)\s+(\d{4})\b", s.lower())  # 31 декабря 2026
    if m:
        mon = next((v for k, v in _MONTHS.items() if m.group(2).startswith(k)), None)
        if mon:
            return (int(m.group(3)), mon, int(m.group(1)))
    return None


def build_timeline(events: List[dict]) -> List[dict]:
    """events: [{date, label, ...}] -> same events sorted chronologically, each annotated with
    `parsed` (bool). Unparseable/undated events keep their input order among themselves and go last."""
    decorated = []
    for i, ev in enumerate(events):
        key = parse_date(ev.get("date"))
        decorated.append((key or _FAR, i, {**ev, "parsed": key is not None}))
    decorated.sort(key=lambda t: (t[0], t[1]))
    return [d[2] for d in decorated]
