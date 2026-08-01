"""Structure-aware splitting: cut a document on its own clause boundaries, then give every part
back the document's identity.

Measured on 2026-07-30 (`spike/clause_grounding_patterns.py`, 12 multi-clause RU contracts, 32
clause questions, real-token budget 448):

| how the document is split                        | answer reached the prompt | context tokens |
|--------------------------------------------------|---------------------------|----------------|
| fixed window, 256 words (the production default) | 0.406                     | 428            |
| clause boundaries, no anchor                     | 0.188                     | 375            |
| whole document, budget raised to 900             | 0.750                     | 794            |
| **clause boundaries + anchor, budget 448**       | **0.812**                 | **395**        |

The two halves are useless apart and that is the whole point:

- **Splitting alone made it worse** (0.406 -> 0.188). A clause query carries two selectors — one
  for the DOCUMENT ("договор на 100000 рублей") and one for the CLAUSE ("какая неустойка"). Cut the
  contract into clauses and the penalty clause's chunk no longer contains the amount, so the query
  can no longer find the right *contract's* penalty clause. Finer granularity buys within-document
  precision by giving up document identification.
- **The anchor pays that back**: a short situating prefix restores identity to every part. Together
  they beat even "give the model the whole document at double the budget" — twice the grounding of
  the production default at slightly *fewer* tokens.

Deliberately no model call. Anthropic's Contextual Retrieval generates the situating sentence with
an LLM, which is unaffordable per chunk at ingest time on a CPU box; for structured documents the
identity is already in the text (title + the clause carrying the amount), so a deterministic
heuristic gets it for free. `integrations/atlanty/etl.py` already does the equivalent for club
content via its template anchor — this is the same idea for uploaded files.

Conservative by construction: `structure_split` returns None unless the text really is a long,
numbered document, so unstructured or short input keeps its current behaviour exactly. And the
anchor is applied ONLY when the text was actually split — a document that stays whole already
states its own identity, so anchoring it would just duplicate its opening line and inflate BM25
term frequencies (measured on the club corpus, whose documents already start with an ETL anchor).
"""
import re

_CLAUSE_NUMBER = r"\d{1,3}(?:\.\d{1,2})?"        # "4" or "4.1"; never "4.1.1"
# A clause opener: "1. ", "12. ", "1.1 " at a line start or after whitespace. Deliberately narrow —
# a looser pattern splits on decimals inside amounts ("0.05") and enumerations inside a sentence.
_CLAUSE_START = re.compile(rf"(?=(?:^|\s){_CLAUSE_NUMBER}\.\s)")
# Citation path: a clause opener STARTS A SENTENCE (preceded by ., !, ?, or newline), which a
# price inside a sentence does not. The SPLITTER and CITATION paths share _CLAUSE_NUMBER but
# must differ on context: _CLAUSE_START's "^|\s" is insufficient to reject "Цена 100.50. Клиент."
# where 100.50 follows a word. Altering _CLAUSE_START here would silently invalidate the measured
# 0.812 grounding figure; only the citation path gets sentence-boundary enforcement.
_CLAUSE_CITE = re.compile(rf"(?:^|[.!?]\s|\n)\s*({_CLAUSE_NUMBER})\.\s")
_MONEY = re.compile(r"\b\d{4,}\s*(?:руб|рубл|₽|USD|EUR)", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")

MIN_CLAUSES = 4          # fewer than this is not a structured document, it is prose with a list
MIN_WORDS = 150          # shorter than this fits a normal budget whole; splitting only adds noise
MAX_WORDS = 64           # target part size; the measured optimum was small parts + an anchor
ANCHOR_WORDS = 18        # cap so the anchor never dominates the clause it annotates


def find_clauses(text):
    """Split `text` on its numbered-clause boundaries. Returns [] when it is not numbered."""
    parts = [p.strip() for p in _CLAUSE_START.split(text or "") if p.strip()]
    return parts if len(parts) >= MIN_CLAUSES else []


def clause_numbers_in(text):
    """The numbered clauses present in `text`, in order of appearance, as strings ("4", "4.1").

    Kept separate from find_clauses because the CITATION needs the numbers while the SPLITTER
    needs the text. Requires a clause to START A SENTENCE (after ., !, ?, or newline), not just
    follow whitespace — this rejects "Цена 100.50." (price mid-sentence) but accepts "1. Предмет.
    2. Стоимость" (genuine clauses).
    """
    if not text:
        return []
    return [m.group(1) for m in _CLAUSE_CITE.finditer(text)]


def anchor_parts(text, title=None, max_words=ANCHOR_WORDS):
    """(head, ident) — the two halves of the anchor, kept separate so a part that already opens
    with the identifier gets only the head prepended instead of repeating itself.

    `head` is the document title (a filename for uploads, which is also a useful retrieval handle
    for "which document" questions). `ident` is the sentence carrying a currency amount — a
    contract's natural identifier — else the opening sentence, truncated to `max_words`.
    """
    sentences = [s.strip() for s in _SENTENCE.split(text or "") if s.strip()]
    ident = next((s for s in sentences if _MONEY.search(s)), sentences[0] if sentences else "")
    ident = " ".join(ident.split()[:max_words])
    return (title or "").strip(), ident


def build_anchor(text, title=None, max_words=ANCHOR_WORDS):
    """The full situating prefix as one string (head + identifier)."""
    head, ident = anchor_parts(text, title, max_words)
    if head and ident:
        return f"{head}. {ident}"
    return head or ident


def structure_split(text, title=None, max_words=MAX_WORDS, min_words=MIN_WORDS,
                    anchor=True):
    """[part, ...] for a long numbered document, or None when the text should be left alone.

    Returning None rather than a one-element list is deliberate: it lets the caller keep its
    existing path byte-for-byte instead of routing unstructured text through new code.
    """
    text = (text or "").strip()
    if not text or len(text.split()) < min_words:
        return None
    clauses = find_clauses(text)
    if not clauses:
        return None

    merged, buf = [], ""
    for clause in clauses:
        if buf and len((buf + " " + clause).split()) > max_words:
            merged.append(buf)
            buf = clause
        else:
            buf = f"{buf} {clause}".strip()
    if buf:
        merged.append(buf)
    if len(merged) < 2:
        return None                      # nothing was gained; let the caller keep the whole text

    if not anchor:
        return merged
    head, ident = anchor_parts(text, title)
    # A part that already opens with the identifier (the first part normally does) gets only the
    # head, so the identity is stated once per part and never duplicated. Comparing against the
    # FULL anchor instead was a real bug: the anchor starts with the title while the part starts
    # with the body, so the check never fired and the first chunk repeated the contract number.
    # Suppress the identifier on any part that ALREADY CONTAINS it, anywhere -- not just at the
    # start. The identifying sentence is itself one of the clauses, so the part holding that clause
    # would otherwise carry it twice (a real duplication seen on both the synthetic corpus and the
    # actual contract PDF: wasted tokens and a doubled BM25 term frequency in one arbitrary chunk).
    probe = " ".join(ident.split()[:4]).lower()
    out = []
    for p in merged:
        already = bool(probe) and probe in p.lower()
        # The trailing "." on the bare head is load-bearing, not cosmetic: a continuation-page
        # part starts directly at a clause ("1. Предметом..."), and _CLAUSE_CITE only recognizes
        # a clause number that STARTS A SENTENCE. "scan_002.pdf 1. Предметом" has no sentence
        # boundary before "1." (a word followed by a space), so clause 1 silently vanished from
        # the citation while still being visibly the first line of the part on screen -- the worst
        # failure mode in a product whose pitch is verbatim citation. "scan_002.pdf. 1. Предметом"
        # gives clause 1 a real sentence boundary to start from, exactly like every other anchor.
        prefix = f"{head}." if already else " ".join(x for x in (head and f"{head}.", ident) if x)
        out.append(f"{prefix} {p}".strip() if prefix else p)
    return out
