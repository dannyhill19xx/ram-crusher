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

_BASIS_CHARS = 12000


def analyze_document(source: Union[str, List[dict]], stream_fn: Callable, *,
                     do_summary: bool = True) -> dict:
    docs = ingest_document(source) if isinstance(source, str) else list(source)
    if not docs:
        return {"card": None, "risks": {"flags": [], "missing_protections": []},
                "summary": "", "source": None, "pages": 0}
    full_text = "\n".join(d.get("text", "") for d in docs)
    src = docs[0].get("source")

    summary = map_reduce_summarize(docs, stream_fn)["summary"] if do_summary else ""
    basis = summary or full_text[:_BASIS_CHARS]           # bounded input for the model-driven steps

    card = build_card(extract_contract(stream_fn, basis), source=src)
    risks = {"flags": risk_flags(stream_fn, basis),        # LLM risk on the bounded basis
             "missing_protections": missing_protections(full_text)}  # deterministic over ALL pages
    return {"card": card, "risks": risks, "summary": summary,
            "source": src, "pages": docs[-1].get("page", 0)}
