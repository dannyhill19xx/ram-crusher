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


def classify(title, text=""):
    """Return a DOC_TYPES key. `title` is checked first (it is usually the document heading);
    the body is the fallback for scans whose title is just a filename."""
    for haystack in ((title or ""), (text or "")[:2000]):
        low = haystack.lower()
        for key, pattern in _RULES:
            if re.search(pattern, low):
                return key
    return "other"
