"""Seeded assets for a presentable launch. Loads the REAL 7B analysis of the sample contract so the
UI opens with content immediately (no wait at demo time). Live upload still uses the real model."""
import json
import os

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CONTRACT = os.path.join(_ROOT, "spike", "legal_demo", "contract.pdf")
_RESULT = os.path.join(_ROOT, "spike", "legal_demo", "demo_out_7b.json")


def demo_preload():
    """Return a preload list for create_legal_app: the sample contract + its real analysis, with the
    document text so search works too. Empty list if the demo assets aren't present."""
    if not (os.path.exists(_CONTRACT) and os.path.exists(_RESULT)):
        return []
    from service.documents import ingest_document
    with open(_RESULT, encoding="utf-8") as fh:
        result = json.load(fh)
    docs = ingest_document(_CONTRACT)
    return [{"source": result.get("source") or "contract.pdf",
             "pages": result.get("pages", 0), "result": result, "docs": docs}]
