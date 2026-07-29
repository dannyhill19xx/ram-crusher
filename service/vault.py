"""Alternative corpus source: a local Obsidian-style markdown vault (a folder
of .md notes with [[wikilinks]]) instead of Postgres. Useful for small
deployments/demos that don't have (or don't want) a database.

Honest scope: the wikilink graph is a CORPUS FORMAT here, not a retrieval
mechanism by itself -- linked note titles are folded into each note's text as
extra context (the same "contextual retrieval" pattern service/etl.py already
uses via _KIND_LEAD, situating a chunk with information it doesn't lexically
contain). Actual ranking is still service/rag.py's hybrid BM25+dense
retrieval, exactly as for every other source -- a vault of notes does not
replace real retrieval, it's just another way to get docs into it."""
import re
from pathlib import Path

_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:\|[^\]]*)?\]\]")


def _title_of(path: Path, text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem


def read_vault(vault_dir) -> list[dict]:
    """Walk `vault_dir` for *.md files -> [{kind, ref_id, domain_id, title, text}, ...],
    the same doc shape service/etl.py's build_docs() produces, so it plugs
    directly into service/rag.py's build_index(). `domain_id` is the note's
    top-level folder (e.g. "raw"/"wiki"/"outputs"), so ChatRequest.domain[]
    filtering works the same way it does for Postgres-sourced docs."""
    root = Path(vault_dir)
    docs = []
    for path in sorted(root.rglob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        title = _title_of(path, text)
        links = sorted(set(_WIKILINK.findall(text)))
        body = _WIKILINK.sub(lambda m: m.group(1), text)   # keep link text, drop [[ ]] syntax
        if links:
            body = f"Связанные заметки: {', '.join(links)}. {body}"
        body = body.strip()
        if not body:
            continue
        rel = path.relative_to(root)
        domain_id = rel.parts[0] if len(rel.parts) > 1 else ""
        # as_posix(): ref_id is a STABLE cross-platform identifier (link dedup, cache keys,
        # persisted mappings) -- str(rel) would emit "raw\a.md" on Windows and "raw/a.md" on
        # Linux for the same note, so the same vault would index under two different ids.
        docs.append({"kind": "note", "ref_id": rel.as_posix(), "domain_id": domain_id,
                     "title": title, "text": body})
    return docs
