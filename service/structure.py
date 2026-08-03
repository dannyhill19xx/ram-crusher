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

The anchor is a RETRIEVAL device and nothing else. `structure_split_pairs` therefore hands back
TWO strings per part — the anchored text to index, and the part's own words to quote — because
until 2026-08-01 the anchored string only ever entered an LLM prompt, and the moment it was put
on screen and exported into a DOCX as archive wording it became a forgery. See that function.
"""
import re

_CLAUSE_NUMBER = r"\d{1,3}(?:\.\d{1,2})?"        # "4" or "4.1"; never "4.1.1"
_CLAUSE_INT = r"\d{1,3}"                         # the same, without a sub-number
# A clause opener: "1. ", "12. ", "1.1 " at a line start or after whitespace. Deliberately narrow —
# a looser pattern splits on decimals inside amounts ("0.05") and enumerations inside a sentence.
_CLAUSE_START = re.compile(rf"(?=(?:^|\s){_CLAUSE_NUMBER}\.\s)")
# Citation path. Two contexts admit a clause opener, and the split between them is the whole
# subtlety -- altering _CLAUSE_START instead would silently invalidate the measured 0.812
# grounding figure, so the two patterns share _CLAUSE_NUMBER and differ only on context:
#
#   1. SENTENCE START (after ., !, ?, or newline): any form, including the sub-numbered "4.1.".
#   2. AFTER PLAIN WHITESPACE: the INTEGER form only ("1.", "12."), and only when the whole
#      whitespace-delimited token is 1-3 digits plus a dot.
#
# Why (2) exists: a real extracted PDF's heading line carries no terminating punctuation, so the
# normal document shape is "ДОГОВОР ПОСТАВКИ № 44/2026 г. Москва 1. Поставщик...". Clause 1 there
# follows a WORD, so a sentence-boundary-only rule dropped it from the citation while it stayed
# visibly the first line of the body -- the worst failure mode in a product whose pitch is
# verbatim citation, and one that commit cce45c9 only patched for the narrower case of a part
# that begins directly with "1.".
# Why (2) is restricted to the integer form: the reason the sentence rule was introduced at all is
# a PRICE mid-sentence -- "Цена товара 100.50. Доставка" is shaped exactly like sub-clause 100.50.
# That shape always has a fractional part, so gating only the sub-numbered form on a sentence
# boundary keeps the price rejected while letting the heading case through. Accepted residue: a
# bare integer of at most three digits immediately followed by ". " mid-sentence ("Итого 100.
# Далее") still reads as a clause; a four-digit amount ("5000. ") does not, because \d{1,3} cannot
# consume it and the lookbehind forbids starting inside a number.
_CLAUSE_CITE = re.compile(
    rf"(?:(?:^|[.!?]\s|\n)\s*({_CLAUSE_NUMBER})|(?<![^\s])({_CLAUSE_INT}))\.\s")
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
    needs the text. A sub-numbered clause ("4.1.") must START A SENTENCE, which rejects a price
    mid-sentence ("Цена 100.50."); a plain integer clause ("1.") is also accepted after ordinary
    whitespace, which is how an unterminated heading line's first clause gets cited. See
    _CLAUSE_CITE for why the two forms are treated differently.

    ORDER OF APPEARANCE, not numeric order: a caller rendering a RANGE from these must order its
    own endpoints, because a page holding an annex restarts the numbering and a part can straddle
    the restart ("14" then "1").
    """
    if not text:
        return []
    return [m.group(1) or m.group(2) for m in _CLAUSE_CITE.finditer(text)]


def clause_bodies(text):
    """{clause number: the text belonging to it}, in document order.

    Exists so a CITATION can be verified instead of trusted. A model told to cite "с указанием
    пункта" may name the clause it means, or may simply number its own output list, and the number
    alone cannot tell those apart. Measured 2026-08-03: GigaChat3.1's risk lines on a lease
    contract were labelled п. 1-4 while their wording came from clauses 4, 10, 5 and 9 — every
    citation wrong. Checking that the cited clause EXISTS would not have caught it, because
    clauses 1-4 do exist there; only comparing the line against that clause's text does.

    Reuses `_CLAUSE_CITE`, the same sentence-boundary rule the citation path already uses, rather
    than review.py's line-start `_DEF`: extracted PDF text runs clauses together inside one
    paragraph, and that is exactly the text citations are shown against.

    A number that repeats (an annex restarting at 1) keeps its FIRST body. Choosing between two
    definitions would be inventing a precision the text does not offer, and the first is the one a
    reader reaches first.
    """
    if not text:
        return {}
    marks = [(m.group(1) or m.group(2), m.start(), m.end()) for m in _CLAUSE_CITE.finditer(text)]
    out = {}
    for i, (num, _start, end) in enumerate(marks):
        stop = marks[i + 1][1] if i + 1 < len(marks) else len(text)
        if num not in out:
            out[num] = text[end:stop].strip()
    return out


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

    The parts are the ANCHORED, indexable strings — byte-for-byte what this function has always
    returned. A caller that also needs to quote the document to a human wants
    `structure_split_pairs`, which returns the un-anchored half alongside.

    Returning None rather than a one-element list is deliberate: it lets the caller keep its
    existing path byte-for-byte instead of routing unstructured text through new code.
    """
    pairs = structure_split_pairs(text, title, max_words, min_words, anchor)
    return None if pairs is None else [indexed for indexed, _quote in pairs]


def structure_split_pairs(text, title=None, max_words=MAX_WORDS, min_words=MIN_WORDS,
                          anchor=True):
    """[(indexed, quote), ...] for a long numbered document, or None to leave the text alone.

    Two strings per part, because they answer different questions and stopped being the same
    string on 2026-08-01:

    - `indexed` — the part with the identity anchor welded on. This is what BM25 sees and scores,
      and it is exactly the artefact the 0.812 grounding figure in the module docstring was
      measured on. Nothing about it changed.
    - `quote` — the part alone: the document's OWN words, no title, no injected sentence.

    They were allowed to be one string for as long as the anchored text only ever entered an LLM
    prompt, where a situating prefix is a help and no one claims it is a citation. The moment it
    was shown to a lawyer and exported into a DOCX as archive wording, it became a forgery:
    `anchor_parts` picks `ident` = the sentence carrying a currency amount, and in a contract that
    sentence IS one of the clauses, so a part cited «п. 8–11» was quoted to the user opening with
    clause 2's price wording. Pasting that into a real contract inserts a clause the source does
    not contain.

    Splitting the string is also what makes the citation honest: clause numbers taken from
    `indexed` are read off a string whose first sentence came from somewhere else in the document,
    while clause numbers taken from `quote` describe the words actually on screen.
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
        return [(p, p) for p in merged]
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
        # `p` is the quotation precisely BECAUSE it is everything the prefix is not: whatever the
        # anchor added to make the part findable is exactly what the archive did not say here.
        out.append((f"{prefix} {p}".strip() if prefix else p, p))
    return out
