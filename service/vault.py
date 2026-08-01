"""Alternative corpus source: a local Obsidian-style markdown vault (a folder
of .md notes with [[wikilinks]]) instead of Postgres. Useful for small
deployments/demos that don't have (or don't want) a database.

Honest scope: the wikilink graph is a CORPUS FORMAT here, not a retrieval
mechanism by itself -- linked note titles are folded into each note's text as
extra context (the same "contextual retrieval" pattern a tenant adapter applies
via its own template anchor, situating a chunk with information it doesn't
lexically contain). Actual ranking is still service/rag.py's hybrid BM25+dense
retrieval, exactly as for every other source -- a vault of notes does not
replace real retrieval, it's just another way to get docs into it."""
import re
from pathlib import Path

_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:\|[^\]]*)?\]\]")
_FALSE = {"0", "false", "no", "off"}
_TRUE = {"1", "true", "yes", "on"}


def _is_public(text: str) -> bool:
    """ACL gate for the files/vault path — the analogue of the DB `is_published` gate. A note is
    public unless its `--- key: value ---` front-matter says otherwise (published:false / private:true),
    so a vault of mixed drafts/personal notes never leaks the private ones into the index."""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].splitlines():
                if ":" in line:
                    k, _, v = line.partition(":")
                    k, v = k.strip().lower(), v.strip().lower()
                    if k == "published" and v in _FALSE:
                        return False
                    if k == "private" and v in _TRUE:
                        return False
    return True


def _title_of(path: Path, text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem


def read_vault(vault_dir) -> list[dict]:
    """Walk `vault_dir` for *.md files -> [{kind, ref_id, domain_id, title, text}, ...],
    the same doc shape a tenant adapter's build_docs() produces, so it plugs
    directly into service/rag.py's build_index(). `domain_id` is the note's
    top-level folder (e.g. "raw"/"wiki"/"outputs"), so ChatRequest.domain[]
    filtering works the same way it does for Postgres-sourced docs."""
    root = Path(vault_dir)
    docs = []
    for path in sorted(root.rglob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if not _is_public(text):                           # ACL gate: never index private/draft notes
            continue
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
        # persisted mappings, citations) -- str(rel) emits "raw\a.md" on Windows and "raw/a.md"
        # on Linux for the same note, so one vault would index under two different ids. This
        # was also the cause of test_domain_id_is_top_level_folder failing on Windows only.
        docs.append({"kind": "note", "ref_id": rel.as_posix(), "domain_id": domain_id,
                     "title": title, "text": body})
    return docs
