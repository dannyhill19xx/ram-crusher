# Legal firm — internal proposal (what we build). 2026-07-23

Companion to the customer deck. Honest engineering: what already exists, what to add, effort/risk,
and where our long-context engine is genuinely relevant vs. where map-reduce is the right tool.

## Strategic note: this validates the engine wedge (with a caveat)
A 300-page case ≈ **150k–200k tokens** — this is the first real customer need for *long-context on
CPU without a GPU*, which is exactly the Phase-1 engine's purpose. **But be honest about the path:**
- **CPU prefill is O(n²)** — stuffing 150k tokens into ONE prompt on CPU takes hours. Infeasible for
  interactive use. So the practical path for "analyze the whole case" is **map-reduce** (chunk →
  summarize each → synthesize), NOT a single long-context prompt.
- The sparse-KV / KV>RAM engine matters for **true single-prompt long context**, which only becomes
  interactive on a **GPU box** (fast prefill) — a future upsell, not the CPU pilot.
- **Conclusion:** sell + ship on **map-reduce RAG** now (feasible on CPU, on-prem); position the
  long-context engine as the growth path for GPU-equipped deployments. Do not overclaim single-prompt
  300-page analysis on a CPU box.

## What already exists (reuse)
- Hybrid RU retrieval (BM25+dense RRF), grounded generation ("only from context" + citations),
  semantic cache, multi-tenant isolation, on-prem deploy, `/metrics`, auth, rate-limit.
- Generic files corpus (`service/vault.py` + markdown) with the front-matter ACL gate (PR #4).

## What to ADD (prioritized)

### P0 — required for a credible pilot
1. **Document ingestion for legal formats.** PDF (native + OCR for scans), DOCX. Today we ingest
   md/txt only. Add a `pdf`/`docx` extractor (pypdf/pdfplumber, python-docx; Tesseract for scans),
   emitting the neutral doc shape **with page numbers** preserved. *Risk: OCR quality on bad scans.*
2. **Page/paragraph-level citations.** Legal requires precise provenance. Extend chunk metadata +
   links to carry `document, page` (and paragraph where possible) so every answer cites "стр. N".
3. **Long-document map-reduce summarization.** New pipeline: chunk the case → summarize each chunk →
   reduce into a structured "key points" list (стороны, требования, доводы, доказательства, даты,
   статус). Feasible on CPU (small per-chunk prompts). This is the "выжимка по делу на 300 стр".

### P1 — the "characteristics / history" pains
4. **Entity/metadata extraction.** Per document/case, extract structured fields: № дела, суд, судья,
   стороны, предмет, даты, инстанция, исход. LLM extraction into a schema → stored as case metadata.
5. **Case card + timeline.** Aggregate a case's documents + extracted dates into a chronology and a
   one-screen карточка дела.
6. **Judge profile (litigation analytics).** Aggregate extracted outcomes across a judge's past cases
   → tendencies, typical timelines, ruling patterns. *Honest: quality depends on how many past cases
   are in their archive; this is descriptive stats over extractions, not prediction.*

### P2 — drafting & review
7. **Report/document drafting from templates.** Fill a firm template from case materials (grounded,
   with citations to source pages).
8. **Error/consistency review pass.** A verification prompt over a draft: broken/incorrect references,
   contradictory dates/amounts, missing mandatory sections. Adversarial "find what's wrong" pattern.

### P3 — stretch / upsell
9. **True single-prompt long context** on a GPU box (fast prefill) — where the Phase-1 sparse-KV /
   KV>RAM engine becomes the differentiator (cross-document reasoning that retrieval can miss).
10. **Legal-RU tuned reranker** (fine-tune on their labelled data) — the QuePasa-grade retrieval lever.

## Model & hardware (honest)
- Accuracy-critical domain → use the largest quality model the box allows; **Apache-2.0 only**
  (never the non-commercial qwen2.5-3b for a paid legal client). Consider a RU-strong model.
- CPU pilot = minutes per large-case analysis (map-reduce). For interactive drafting at scale or
  single-prompt long context, spec a GPU box — present as a performance tier, not a hidden cost.

## Risks to name up front
- **Hallucination in a high-stakes domain** → mitigated by grounded-only answers + mandatory
  source citations + human-in-the-loop; state it, don't hide it.
- **OCR/format variety** of real legal docs → pilot on THEIR actual files early to surface this.
- **Judge-analytics expectations** → set as descriptive (past patterns), not predictive.

## Suggested pilot scope (2–3 weeks)
P0 (PDF/DOCX + page citations + map-reduce выжимка) on 5–10 of their real cases, in their contour,
demoing the three deck scenarios. Success metric agreed with them (hours saved per case / search
hit-rate). P1/P2 follow if the pilot lands.
