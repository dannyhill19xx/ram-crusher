"""Document types of the holding's legal work, and a deterministic classifier.

No model call on purpose: classification runs on every file during a bulk archive seed, where a
per-document model pass would take hours on CPU. Rules are ordered most-specific-first, because
"договор залога" contains "договор" and the generic rule would otherwise shadow it.

A document the rules do not recognise is labelled `other`, never guessed. A wrong type is worse
than no type: the type is a search filter, so a misfiled document silently disappears from the
lawyer's results.
"""
import re

DOC_TYPES = {
    "supply": "Договор поставки",
    "lease": "Договор аренды",
    "pledge": "Договор залога",
    "surety": "Договор поручительства",
    "credit": "Кредитное соглашение",
    "leasing": "Договор лизинга",
    "insurance": "Договор страхования",
    "addendum": "Доп. соглашение",
    "disagreement": "Протокол разногласий",
    "claim": "Претензия",
    "lawsuit": "Исковое заявление",
    "local": "Локальный документ",
    "other": "Прочее",
}

# Ordered: the first match wins, so specific contract kinds precede the generic ones.
_RULES = [
    ("disagreement", r"протокол\s+разногласий"),
    ("addendum", r"дополнительное\s+соглашение|доп\.\s*соглашение"),
    ("claim", r"\bпретензия\b"),
    ("lawsuit", r"исковое\s+заявление|\bиск\b"),
    ("pledge", r"договор\s+залога|\bзалог[а-я]*\s+товаров"),
    ("surety", r"договор\s+поручительства|\bпоручительств"),
    ("credit", r"кредитн\w+\s+соглашение|кредитн\w+\s+договор"),
    ("leasing", r"договор\s+лизинга|\bлизинг"),
    ("insurance", r"договор\s+страхования|\bстрахован"),
    ("supply", r"договор\s+поставки"),
    ("lease", r"договор\s+аренды"),
    ("local", r"положение\s+о\b|регламент\b|инструкция\b|приказ\b"),
]


BODY_SCAN_CHARS = 6000   # wide enough for a multi-page preamble; safe because earliest-match wins


def classify(title, text=""):
    """Return a DOC_TYPES key.

    The title is authoritative when it carries signal — it is normally the document's own heading.
    Falling back to the body, the winner is the match that appears EARLIEST, not the first rule in
    the list: a document names itself at the top, while "иск" in a dispute clause or "Страхование
    груза" in a delivery clause appear far below. Measured 2026-08-01: with first-rule-wins, a
    supply contract whose title was a scan filename was filed as `lawsuit` because its ordinary
    dispute clause said "иск" — and a misfiled document silently vanishes from the lawyer's filter.

    Known edge, accepted rather than patched: a rival keyword sitting ABOVE the heading still wins
    — e.g. front-matter "Страхование ответственности сторон произведено..." before "ДОГОВОР
    ПОСТАВКИ" files the contract as `insurance` (measured 2026-08-01, keyword at offset 78 vs
    heading at 150). Far narrower than the bug it replaced, which triggered on a match ANYWHERE in
    the document. A third heuristic stacked on the other two would cost predictability.

    NOTE ON THE COST OF A WRONG GUESS: earlier text here said "the type is editable after ingest,
    so a wrong guess costs one click". That was never true — there is no edit route, no edit UI and
    no per-document type field a user can change. Until one exists, a misclassification is
    permanent until re-ingest, and the accepted edges above are more expensive than they look.
    """
    low_title = (title or "").lower()
    for key, pattern in _RULES:
        if re.search(pattern, low_title):
            return key
    low_body = (text or "")[:BODY_SCAN_CHARS].lower()
    best = None
    for key, pattern in _RULES:
        m = re.search(pattern, low_body)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), key)
    return best[1] if best else "other"
