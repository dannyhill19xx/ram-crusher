"""Rendering a citation a lawyer can verify.

A part usually spans several clauses (service/structure.py groups them to reach its size target),
so the citation shows the RANGE it covers. Naming one clause would misstate a precision the
retrieval unit does not have; the specific matching clause is highlighted when the document opens.
"""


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
