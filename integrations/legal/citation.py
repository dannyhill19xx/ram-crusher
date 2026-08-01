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
        bits.append(f"п. {nums[0]}–{nums[-1]}")
    return " · ".join(bits)
