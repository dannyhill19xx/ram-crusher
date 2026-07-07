"""Map PUBLIC mp-core-api content -> RAG docs. Privacy rule (spec §6): index only
club-wide public content. NEVER index private Message.Body (ConversationParticipant
ACL) or mask-gated UserProfile fields. This module is the single enforcement point;
tests lock it. The production DB provider is `postgres_rows`; unit tests inject rows."""

# The ONLY kinds we ever emit. Anything else (message/profile/user) is forbidden.
PUBLIC_KINDS = frozenset({"community", "event", "post", "comment"})


def _doc(kind, ref_id, title, parts, domain_id):
    text = " ".join(p for p in parts if p and str(p).strip()).strip()
    if not text or not title:
        return None
    return {"kind": kind, "ref_id": str(ref_id), "domain_id": str(domain_id) if domain_id else "",
            "title": str(title), "text": text}


def build_docs(rows):
    """rows: {departments, events, posts, comments: [dict,...]} -> [doc,...].
    Applies the public-only gates: events Status==Published, posts/comments deleted_at is None."""
    docs = []
    for d in rows.get("departments", []):
        doc = _doc("community", d["id"], d.get("name"),
                   [d.get("name"), d.get("subtitle"), d.get("description"), d.get("constitution")],
                   d["id"])
        if doc:
            docs.append(doc)
    for e in rows.get("events", []):
        if str(e.get("status", "")).lower() != "published":
            continue
        doc = _doc("event", e["id"], e.get("title"),
                   [e.get("title"), e.get("short_description"), e.get("description"),
                    e.get("target_audience"), e.get("speaker_name")], e.get("community_id"))
        if doc:
            docs.append(doc)
    for p in rows.get("posts", []):
        if p.get("deleted_at") is not None:
            continue
        doc = _doc("post", p["id"], p.get("title") or "Пост",
                   [p.get("title"), p.get("text") or p.get("markdown")], p.get("community_id"))
        if doc:
            docs.append(doc)
    for c in rows.get("comments", []):
        if c.get("deleted_at") is not None:
            continue
        doc = _doc("comment", c["id"], "Комментарий", [c.get("body")], c.get("community_id"))
        if doc:
            docs.append(doc)
    # messages / user_profiles / users are intentionally NOT handled -> never indexed.
    return docs


def postgres_rows(dsn):
    """Production provider: read the public tables from Postgres into the build_docs shape.
    Uses psycopg (import here so unit tests need no DB driver)."""
    import psycopg
    from psycopg.rows import dict_row
    out = {}
    q = {
        "departments": "SELECT id, name, subtitle, description, constitution FROM departments",
        "events": ("SELECT id, title, short_description, description, target_audience, "
                   "speaker_name, community_id, status FROM events WHERE status = 'Published'"),
        "posts": ("SELECT id, title, text, markdown, community_id, deleted_at, published_at "
                  "FROM posts WHERE deleted_at IS NULL AND published_at IS NOT NULL"),
        "comments": ("SELECT c.id, c.body, c.post_id, p.community_id, c.deleted_at "
                     "FROM comments c JOIN posts p ON p.id = c.post_id "
                     "WHERE c.deleted_at IS NULL AND p.deleted_at IS NULL"),
    }
    with psycopg.connect(dsn) as conn:
        for key, sql in q.items():
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(sql)
                out[key] = cur.fetchall()
    return out
