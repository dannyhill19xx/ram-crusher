"""Rendering a citation a lawyer can verify.

A part usually spans several clauses (service/structure.py groups them to reach its size target),
so the citation shows the RANGE it covers. Naming one clause would misstate a precision the
retrieval unit does not have; the specific matching clause is highlighted when the document opens.
"""
import re

# A risk/issue line opens with the clause it refers to. Defined HERE, next to the verification
# that uses it, rather than in report.py: two copies of one pattern drift, and the renderer must
# not be able to recognise a citation the verifier would not.
_CLAUSE_LEAD = re.compile(r"^(?:п\.?\s*)?(\d{1,3}(?:\.\d{1,3})?)\s*[.)]\s+(?=\S)")

_CONTENT_WORD = re.compile(r"[а-яё]{5,}", re.I)

# A model line may cite the clause it means, or may just be numbering its own output list. The
# number alone cannot tell those apart, so the line is checked against the clause it names.
#
# Measured 2026-08-03 on three real contracts, two models, 24 numbered lines:
#   Qwen2.5-7B, which cites clauses   -- overlap min 0.53, median 0.67, max 1.00; and the claimed
#                                        clause was the best-matching clause 9 times out of 9
#   GigaChat3.1, which numbers a list -- overlap min 0.00, median 0.00, max 0.14; the claimed
#                                        clause was the best match 0 times out of 15
# The gap between 0.14 and 0.53 is empty, so anything in it classifies both sets perfectly. 0.35
# sits in the middle with margin on each side. Re-measure if the prompt or the model changes; the
# quantity is a property of how a given model writes, not a universal constant.
CITATION_SUPPORT_FLOOR = 0.35


def clause_supports(payload: str, clause_text: str) -> bool:
    """Does the clause a line cites actually contain what the line says?

    Share of the line's content words (5+ Cyrillic letters, so numbers and short function words
    cannot carry the match) that appear in the cited clause. An empty payload or a missing clause
    is False: the point is to refuse to vouch, not to guess.
    """
    words = {w.lower() for w in _CONTENT_WORD.findall(payload or "")}
    if not words or not clause_text:
        return False
    in_clause = {w.lower() for w in _CONTENT_WORD.findall(clause_text)}
    return len(words & in_clause) / len(words) >= CITATION_SUPPORT_FLOOR


def verified_clause(line: str, bodies: dict):
    """The clause number `line` cites, but ONLY if that clause's text backs it up. Otherwise None.

    `bodies` comes from service.structure.clause_bodies(document_text). With no bodies -- an
    unnumbered document, or a caller that has no text to check against -- this returns None
    rather than passing the number through: an unverifiable citation is exactly what this exists
    to stop being rendered as a verified one.
    """
    m = _CLAUSE_LEAD.match(line or "")
    if not m or not bodies:
        return None
    num = m.group(1)
    return num if clause_supports(line[m.end():], bodies.get(num, "")) else None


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
