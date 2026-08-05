"""Rendering a citation a lawyer can verify.

A part usually spans several clauses (service/structure.py groups them to reach its size target),
so the citation shows the RANGE it covers. Naming one clause would misstate a precision the
retrieval unit does not have; the specific matching clause is highlighted when the document opens.
"""
import re

# A risk/issue line opens with the clause it refers to. Defined HERE, next to the verification
# that uses it, rather than in report.py: two copies of one pattern drift, and the renderer must
# not be able to recognise a citation the verifier would not.
#
# TWO SHAPES, because models write the reference differently and an unrecognised form is
# indistinguishable from a wrong one:
#   "6. текст" / "4.1) текст"  -- a bare number, so it MUST be followed by "." or ")" or it would
#                                 swallow "850000 рублей составляет..." as a citation of clause 850
#   "п. 6 — текст"             -- the "п." prefix already says it is a clause, so the separator may
#                                 be a dash, a colon, a dot or nothing
# The second shape was missing until 2026-08-03 and it cost a wrong conclusion: told to write
# "п. <номер> — <последствие>", GigaChat3.1 began citing REAL clauses, and the verifier scored it
# 0 of 8 because the line never matched at all. A working fix looked like a failed one.
_CLAUSE_LEAD = re.compile(
    r"^(?:"
    r"п\.?\s*(?P<prefixed>\d{1,3}(?:\.\d{1,3})?)\s*(?:[.):]|[—–-])?\s+"
    r"|(?P<bare>\d{1,3}(?:\.\d{1,3})?)\s*[.)]\s+"
    r")(?=\S)")


def _lead_number(m):
    return m.group("prefixed") or m.group("bare")

_CONTENT_WORD = re.compile(r"[а-яё]{4,}", re.I)

# Words are compared by their first five letters, not as whole forms, because Russian inflects and
# a paraphrase is the output we want. "Арендатором"/"Арендатор", "расторжение"/"расторгнуть",
# "уведомлении"/"уведомив" are one word to a reader and three mismatches to a set: measured, a
# correctly-cited paraphrase overlapped its own clause by 1 word in 7 under exact matching.
#
# Four rules were scored on the same labelled generations -- 18 hand-checked correct citations,
# 15 hand-checked list indices, and 7 correct-but-heavily-paraphrased lines:
#
#   rule                  correct kept   indices refused   paraphrase recovered
#   exact word forms         18/18           15/15               5/7
#   snowball stemmer         18/18           15/15               6/7
#   FIVE-LETTER PREFIX       18/18           15/15               7/7
#   stemmer + prefix         18/18           14/15               7/7   <- let a false one through
#
# The prefix wins on every set and needs no stemmer. Stemming on TOP of it over-merges and admits
# a citation that is wrong, which is the one error this whole mechanism exists to prevent.
_STEM_LEN = 5


def _norm(word: str) -> str:
    return word.lower()[:_STEM_LEN]

# A model line may cite the clause it means, or may just be numbering its own output list. The
# number alone cannot tell those apart, so the line is checked against the document.
#
# THE RULE IS "IS THIS THE CLAUSE THE LINE RESEMBLES MOST", not "did the line quote the clause".
# The first version used an absolute overlap threshold and it punished exactly the output the
# product wants. _RISK_SYS asks for a CONSEQUENCE ("чем это грозит нашей стороне"), not a
# restatement, so a good line paraphrases. Measured 2026-08-03, three contracts, two models:
#
#   model     prompt   lines   absolute >= 0.35   best-match
#   Qwen      prose      9        9 (100%)         9 (100%)
#   Qwen      explicit   7        2 ( 29%)         5 ( 71%)
#   GigaChat  prose     15        0 (  0%)         0 (  0%)
#   GigaChat  explicit   9        9 (100%)         9 (100%)
#
# The absolute rule threw away five of seven CORRECT citations from Qwen the moment the prompt
# made it paraphrase (checked by hand: the clause numbers were right). Best-match recovered them
# and was never worse in any cell -- including the one that matters, GigaChat's list indices,
# which it still rejects 15 times out of 15.
#
# The floor exists because "best" is meaningless without one: with no bar, some clause is always
# the closest and the check would vouch for noise. 0.15 is below every honest line measured and
# above every list index; a line resembling no clause at all is refused.
CITATION_MATCH_FLOOR = 0.15


def _overlap(payload: str, clause_text: str) -> float:
    """Share of the line's content words present in a clause, compared by five-letter prefix.
    Digits and words under four letters are excluded so they cannot carry the match."""
    words = {_norm(w) for w in _CONTENT_WORD.findall(payload or "")}
    if not words or not clause_text:
        return 0.0
    return len(words & {_norm(w) for w in _CONTENT_WORD.findall(clause_text)}) / len(words)


def clause_supports(payload: str, clause_text: str, bodies: dict = None) -> bool:
    """Is `clause_text` the clause `payload` refers to?

    With `bodies`, the question is comparative: no other clause may resemble the line more. That
    is what distinguishes a real reference from a list index whose number happens to exist.
    Without `bodies` there is nothing to compare against, so only the floor applies -- kept for
    callers that hold a single clause and no document.
    """
    score = _overlap(payload, clause_text)
    if score < CITATION_MATCH_FLOOR:
        return False
    if not bodies:
        return True
    return score >= max(_overlap(payload, b) for b in bodies.values())


def verified_clause(line: str, bodies: dict):
    """The clause number `line` cites, but ONLY if the document backs it up. Otherwise None.

    `bodies` comes from service.structure.clause_bodies(document_text). With no bodies -- an
    unnumbered document, or a caller with no text to check against -- this returns None rather
    than passing the number through: an unverifiable citation is exactly what this exists to stop
    being rendered as a verified one.
    """
    m = _CLAUSE_LEAD.match(line or "")
    if not m or not bodies:
        return None
    num = _lead_number(m)
    return num if clause_supports(line[m.end():], bodies.get(num, ""), bodies) else None


def format_citation(title, page, clause_nums):
    """'Договор залога № 88 · стр. 2 · п. 5–9'. Absent parts are omitted, never invented.

    Returns UNESCAPED text: `title` comes from a document and may contain markup. Callers
    rendering into HTML must escape it (the web UI does). Escaping here would corrupt the
    string for non-HTML consumers such as the DOCX export.
    """
    bits = [str(title).strip()] if title else []
    if page is not None:
        bits.append(f"стр. {page}")
    nums = [n for n in (clause_nums or []) if n]
    if len(nums) == 1:
        bits.append(f"п. {nums[0]}")
    elif len(nums) > 1:
        # A RANGE is only honest when the numbers actually ascend. A page carrying an annex
        # restarts numbering, so the part's clauses read e.g. ['12','13','14','1'] and
        # first-to-last rendered "п. 12–1" — a backwards range, which states nothing a lawyer
        # can act on. Measured 2026-08-01 through the real ingest path; it became MORE reachable
        # once the citation stopped silently dropping the annex's own clause 1.
        keys = [_sort_key(n) for n in nums]
        bits.append(f"п. {nums[0]}–{nums[-1]}" if keys == sorted(keys)
                    else "п. " + ", ".join(nums))
    return " · ".join(bits)


def _sort_key(num):
    """('4', '4.1') -> (4,) / (4, 1), so ordering is numeric rather than lexicographic —
    otherwise '10' sorts before '9' and an ordinary contract looks like a restarted annex."""
    try:
        return tuple(int(p) for p in str(num).split("."))
    except ValueError:
        return (0,)
