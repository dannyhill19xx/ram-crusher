"""Reproducible benchmark harness — the measuring stick for speed AND quality.

Why this exists: `spike/` holds ~15 one-off measurement scripts whose numbers live in
prose (SPIKE.md / PROGRESS.md). That is fine for a research log and useless as a
regression gate: you cannot tell whether today's change made the product faster,
slower, or merely differently-noisy. This package produces ONE comparable record per
run (hardware + toolchain fingerprint + suite metrics), stores it, and diffs it against
a pinned baseline — so a speed win that costs retrieval quality is rejected, not shipped.
"""
