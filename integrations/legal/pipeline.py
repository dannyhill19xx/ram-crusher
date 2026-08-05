"""End-to-end legal document analysis (ties P0+P1 together).

analyze_document: a file (or pre-built page-docs) -> {card, risks, summary, source, pages}.
Scale-honest: the model-driven steps (summary, field extraction, LLM risk flags) run on a BOUNDED
basis — the map-reduce summary for large documents, or the head for small ones — so a 300-page
contract never becomes one impossible CPU prompt. The deterministic missing-clause scan runs over the
FULL text (cheap substring search), so a real protective-clause gap is caught regardless of size.
"""
import os
from typing import Callable, List, Union

from service.documents import ingest_document
from service.structure import clause_bodies
from service.summarize import map_reduce_summarize
from integrations.legal.citation import verified_clause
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


def _single_pass_summary() -> bool:
    """One summary pass over the whole document instead of one per page, when it fits.

    This is where most of the measured win lives, and not for the reason first assumed. Fewer
    model calls is the mechanism: a two-page document went from three summary calls (two map plus a
    reduce) to one, each of which was paying a full prefill. Measured in-process with Qwen,
    708 s -> 431 s with RAG_SHARED_PREFIX (-39%); through llama-server with GigaChat IQ3_M,
    510 s -> 305 s (-40%). So it pays on BOTH backends, not only where a server caches prefixes.

    Off by default because it changes how a summary is composed, and pairing it with
    RAG_SHARED_PREFIX is what makes the contexts identical. Read per call so an operator can switch
    both together.
    """
    return os.getenv("LEGAL_SINGLE_PASS_SUMMARY", "").strip().lower() in {"1", "true", "yes", "on", "да"}


def analyze_document(source: Union[str, List[dict]], stream_fn: Callable, *,
                     do_summary: bool = True, count_tokens=None) -> dict:
    docs = ingest_document(source) if isinstance(source, str) else list(source)
    if not docs:
        return {"card": None, "risks": {"flags": [], "missing_protections": []},
                "summary": "", "source": None, "pages": 0, "summary_truncated": False}
    full_text = "\n".join(d.get("text", "") for d in docs)
    src = docs[0].get("source")

    # A document that fits ONE prompt is summarised in one pass, so all four passes over it --
    # summary, field extraction, risk flags, review -- see the IDENTICAL context. That is what lets
    # a server's prefix cache hit: with per-page map chunks the summary's context differs from the
    # rest and the document gets re-prefilled. `_EXTRACT_BOUND` already means "fits one prompt", so
    # this reuses the decision the pipeline was already making rather than inventing a second one.
    #
    # Above the bound nothing changes: map-reduce exists so a 300-page contract never becomes one
    # impossible CPU prompt, and that guarantee is not for sale.
    fits_one_prompt = len(full_text) <= _EXTRACT_BOUND
    if not do_summary:
        sm = {"summary": "", "truncated": False}
    elif fits_one_prompt and _single_pass_summary():
        sm = map_reduce_summarize([{"text": full_text, "page": docs[0].get("page")}], stream_fn,
                                  max_map_tokens=_MAX_MAP_TOKENS, count_tokens=count_tokens)
    else:
        sm = map_reduce_summarize(docs, stream_fn, max_map_tokens=_MAX_MAP_TOKENS,
                                 count_tokens=count_tokens)
    summary, summary_truncated = sm["summary"], sm.get("truncated", False)
    # Field extraction + LLM risk read the FULL text when it fits one prompt (keeps fields a summary
    # would drop); only very large documents fall back to the map-reduce summary.
    analysis_basis = full_text if len(full_text) <= _EXTRACT_BOUND else (summary or full_text[:_EXTRACT_BOUND])

    card = build_card(extract_contract(stream_fn, analysis_basis), source=src)
    flags = risk_flags(stream_fn, analysis_basis)
    # VERIFY every clause a risk line cites against the clause's own text, here, where the
    # document is in hand. A renderer sees only "1. ..." and cannot tell a clause reference from
    # a list index; measured 2026-08-03, one model numbered its output list while the wording came
    # from entirely different clauses, and all four citations shown were wrong. Keyed by line text
    # so later de-duplication cannot slide the numbers onto the wrong lines.
    bodies = clause_bodies(full_text)
    risks = {"flags": flags,
             "flag_clauses": {f: verified_clause(f, bodies) for f in flags},
             "missing_protections": missing_protections(full_text)}  # deterministic over ALL pages
    return {"card": card, "risks": risks, "summary": summary,
            "source": src, "pages": docs[-1].get("page", 0),
            "summary_truncated": summary_truncated,
            "basis": "full_text" if len(full_text) <= _EXTRACT_BOUND else "summary"}
