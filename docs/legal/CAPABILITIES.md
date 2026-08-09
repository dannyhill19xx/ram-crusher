# Legal (holding in-house) — capability status vs P0–P3

Honest mapping of the customer-facing deck to what is actually implemented, and the CPU-vs-GPU
tradeoff. Transactional focus (contracts / risk / tax / banking-leasing-insurance), not litigation.

Modules split across two repositories on 2026-08-06. `service/` and `ramcrusher/` are the engine,
here; anything marked **app:** is in `github.com/dannyhill19xx/legal-appliance` (private), which
consumes the engine as the `ramcrusher-engine` wheel.

## Implemented (tested, CPU-feasible)

| # | Capability | Module | Notes |
|---|---|---|---|
| P0.1 | PDF / DOCX / TXT ingestion, per-page | `service/documents.py` | pypdf/python-docx lazy; PDF = real pages, DOCX/TXT = pseudo-pages (flagged `approx`) |
| P0.2 | Page-level citations | `ramcrusher/store.py`, `service/rag.py` | chunk carries `page`; answers cite "[title, стр. N]"; links carry `page` |
| P0.3 | Long-document summary | `service/summarize.py` | map-reduce (hierarchical) — a 300-page contract never becomes one CPU prompt |
| P1.4 | Field extraction | `service/extract.py` | robust JSON parse, schema-constrained |
| P1.5 | Contract card + deadlines timeline | app: `legal_appliance/contracts.py`, `timeline.py` | RU/ISO date parsing; undated flagged, never dropped |
| P1.6 | Risk analysis | app: `legal_appliance/contracts.py` | **deterministic** missing-clause scan (model-free) + LLM risk flags |
| P2.7 | Grounded drafting | `service/draft.py` | contracts/addenda/protocols/claims; gaps flagged `[требует уточнения]` |
| P2.8 | Document review | `service/review.py` | **deterministic** broken cross-reference detector + LLM issues |
| — | End-to-end | app: `legal_appliance/pipeline.py` | `analyze_document()` → card + risks + summary |

## P3 — upsell / future (hooks in place, heavy part out of scope here)

- **P3.9 True single-prompt long context (KV > RAM).** Config flag `RAG_LONG_CONTEXT` routes to the
  sparse-KV fork engine (`~/lc`, RC_KV_* env). **Honest:** interactive only on a **GPU/large box**
  (CPU prefill of ~150k tokens = hours). On CPU the map-reduce path (P0.3) is the answer; the engine
  is the growth tier for cross-document reasoning that retrieval/map-reduce can miss.
- **P3.10 Legal-RU tuned reranker.** `legal_appliance/synth_pairs.py` (app) GENERATES (query, ref_id)
  training pairs from the corpus. The CrossEncoder fine-tune itself needs labelled data + GPU and is
  **not** done here.

## Scale honesty (how the pipeline stays CPU-feasible)
Model-driven steps (summary, extraction, LLM risk flags) run on a **bounded basis** — the map-reduce
summary for large docs, or the head for small ones. The **deterministic** checks (missing protective
clauses, broken cross-references) run over the **full** text (cheap substring/regex), so real gaps are
caught regardless of document size and without a model.

## Non-negotiables
- **Human-in-the-loop:** every output is a draft / a candidate finding; the lawyer decides and is
  responsible. Risk/tax outputs are decision support, not legal or tax advice.
- **Provenance:** answers and findings carry source citations (document, page/clause).
- **Sovereignty:** on-prem; documents never leave the holding's contour.
