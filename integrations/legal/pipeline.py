"""End-to-end legal document analysis (ties P0+P1 together).

analyze_document: a file (or pre-built page-docs) -> {card, risks, summary, source, pages}.
Scale-honest: the model-driven steps (summary, field extraction, LLM risk flags) run on a BOUNDED
basis — the map-reduce summary for large documents, or the head for small ones — so a 300-page
contract never becomes one impossible CPU prompt. The deterministic missing-clause scan runs over the
FULL text (cheap substring search), so a real protective-clause gap is caught regardless of size.
"""
from typing import Callable, List, Union

from service.documents import ingest_document
from service.summarize import map_reduce_summarize
from integrations.legal.contracts import build_card, extract_contract, missing_protections, risk_flags

# A single extraction/risk prompt reads the FULL text when it fits this many chars (~one prompt);
# only genuinely large documents fall back to the summary. Extracting from the summary was shown to
# DROP present fields (e.g. обеспечение) — the adversarial verification caught this — so prefer full text.
_EXTRACT_BOUND = 8000


# Per-page summary budget. The engine default of 256 was too small for an ordinary contract page:
# measured 2026-08-02 on the seeded demo archive, two of four summaries ended MID-WORD ("...только
# с согласия Заказчика.\n8. Зак"), both landing exactly on 256 tokens, while one that finished by
# itself used 215. A twelve-clause page needs roughly 350. 512 fits that with headroom and still
# bounds decode time, which is the reason a cap exists at all.
#
# Raising it only moves the cliff, so it is half the fix: `summary_truncated` below reports when
# the ceiling is still reached, because a summary that stops mid-word and says nothing about it is
# the same defect as a citation that names the wrong clause.
_MAX_MAP_TOKENS = 512


def analyze_document(source: Union[str, List[dict]], stream_fn: Callable, *,
                     do_summary: bool = True, count_tokens=None) -> dict:
    docs = ingest_document(source) if isinstance(source, str) else list(source)
    if not docs:
        return {"card": None, "risks": {"flags": [], "missing_protections": []},
                "summary": "", "source": None, "pages": 0, "summary_truncated": False}
    full_text = "\n".join(d.get("text", "") for d in docs)
    src = docs[0].get("source")

    sm = (map_reduce_summarize(docs, stream_fn, max_map_tokens=_MAX_MAP_TOKENS,
                               count_tokens=count_tokens)
          if do_summary else {"summary": "", "truncated": False})
    summary, summary_truncated = sm["summary"], sm.get("truncated", False)
    # Field extraction + LLM risk read the FULL text when it fits one prompt (keeps fields a summary
    # would drop); only very large documents fall back to the map-reduce summary.
    analysis_basis = full_text if len(full_text) <= _EXTRACT_BOUND else (summary or full_text[:_EXTRACT_BOUND])

    card = build_card(extract_contract(stream_fn, analysis_basis), source=src)
    risks = {"flags": risk_flags(stream_fn, analysis_basis),
             "missing_protections": missing_protections(full_text)}  # deterministic over ALL pages
    return {"card": card, "risks": risks, "summary": summary,
            "source": src, "pages": docs[-1].get("page", 0),
            "summary_truncated": summary_truncated,
            "basis": "full_text" if len(full_text) <= _EXTRACT_BOUND else "summary"}
