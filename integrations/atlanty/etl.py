"""Map PUBLIC mp-core-api content -> RAG docs, for the Atlanty customer
integration. Privacy rule (spec §6): index only club-wide public content.
NEVER index private Message.Body (ConversationParticipant ACL) or mask-gated
UserProfile fields. This module is the single enforcement point; tests lock
it.

This is a CUSTOMER-SPECIFIC ADAPTER, not part of the core `service/` product
-- it is the one place in this codebase that knows Atlanty's exact Postgres
schema (mp-core-api). Nothing under service/ imports from here; sync.py in
this package pushes the resulting documents into the core service's public
ingestion API (POST /documents) with Atlanty's own tenant API key -- Atlanty
integrates INTO the product, the product does not reach into Atlanty.

The production DB provider is `postgres_rows`; unit tests inject rows."""

# The ONLY kinds we ever emit. Anything else (message/profile/user) is forbidden.
PUBLIC_KINDS = frozenset({"community", "event", "post", "comment"})


# Category anchor prepended to each doc's text. Bridges the LEXICAL GAP: an event's text is
# "Митап по нетворкингу" / "летучка" (no category word), so a category query like "какие
# мероприятия" would miss it and BM25 pulls communities instead. The lead-in injects the natural
# query terms ("мероприятие"/"событие") so lexical retrieval reaches the right kind.
_KIND_LEAD = {
    "community": "Сообщество клуба (КВК)",
    "event": "Мероприятие клуба (событие)",
    "post": "Публикация в клубе (пост)",
    "comment": "Комментарий",
}


def _doc(kind, ref_id, title, parts, domain_id, community=None):
    text = " ".join(str(p) for p in parts if p and str(p).strip()).strip()
    if not text or not title:
        return None
    # Contextual chunk (sovereign 'Contextual Retrieval'): situate the chunk with its kind AND its
    # community name, so a topic-in-community query ("мероприятия про финансы") reaches an event
    # whose own text lacks the topic word but whose КВК carries it.
    lead = _KIND_LEAD.get(kind)
    if lead:
        text = f"{lead} в сообществе «{community}»: {text}" if community else f"{lead}: {text}"
    return {"kind": kind, "ref_id": str(ref_id), "domain_id": str(domain_id) if domain_id else "",
            "title": str(title), "text": text}


def build_docs(rows, context_fn=None):
    """rows: {departments, events, posts, comments: [dict,...]} -> [doc,...].
    Applies the public-only gates: events Status==Published (excludes Draft/Cancelled/Completed),
    posts IsPublished==true (the app's canonical public gate), posts/comments deleted_at is None.

    The always-on template anchor (kind + КВК name + date) is our sovereign 'Contextual Retrieval'.
    `context_fn(doc) -> str` is an optional LLM-based extra: it prepends a situating sentence to each
    chunk's text — worthwhile when LONG posts get split into fragments; marginal for atomic entities."""
    docs = []
    # community-id -> name, to situate event/post/comment chunks with their КВК (contextual chunk).
    dept_names = {str(d["id"]): d.get("name") for d in rows.get("departments", []) if d.get("id")}
    for d in rows.get("departments", []):
        doc = _doc("community", d["id"], d.get("name"),
                   [d.get("name"), d.get("subtitle"), d.get("description"), d.get("constitution")],
                   d["id"])
        if doc:
            docs.append(doc)
    for e in rows.get("events", []):
        if str(e.get("status", "")).lower() != "published":
            continue
        when = e.get("start_at")
        doc = _doc("event", e["id"], e.get("title"),
                   [e.get("title"), (f"Дата: {when}." if when else None),
                    e.get("short_description"), e.get("description"),
                    e.get("target_audience"), e.get("speaker_name")], e.get("community_id"),
                   community=dept_names.get(str(e.get("community_id"))))
        if doc:
            docs.append(doc)
    for p in rows.get("posts", []):
        if p.get("deleted_at") is not None:
            continue
        # Canonical public gate (verified 2026-07-12 against real schema): the app defines a public
        # post as IsPublished==true EVERYWHERE (UnifiedFeedRepository, SearchRepository, PostRepository
        # ×10) — NOT published_at IS NOT NULL. Post.IsPublished is bool? and the app orders by
        # `PublishedAt ?? CreatedAt`, so a published post can have published_at=null (we'd MISS it) and
        # an unpublished one can retain a stale published_at (we'd LEAK it → privacy breach). Fail-closed.
        if p.get("is_published") is not True:
            continue
        doc = _doc("post", p["id"], p.get("title") or "Пост",
                   [p.get("title"), p.get("text") or p.get("markdown")], p.get("community_id"),
                   community=dept_names.get(str(p.get("community_id"))))
        if doc:
            docs.append(doc)
    for c in rows.get("comments", []):
        if c.get("deleted_at") is not None:
            continue
        doc = _doc("comment", c["id"], "Комментарий", [c.get("body")], c.get("community_id"),
                   community=dept_names.get(str(c.get("community_id"))))
        if doc:
            docs.append(doc)
    # messages / user_profiles / users are intentionally NOT handled -> never indexed.
    if context_fn is not None:                        # optional LLM situating context (Lever 3)
        for d in docs:
            try:
                ctx = (context_fn(d) or "").strip()
                if ctx:
                    d["text"] = f"{ctx} {d['text']}"
            except Exception:
                pass                                 # never let context-gen break ingest
    return docs


# SQL for the public tables — verified against the REAL EF-generated schema (2026-07-12, all four
# queries executed cleanly against a fresh `dotnet ef database update` DB):
#   table `post` is SINGULAR (PostConfiguration.ToTable("post")); `departments`/`events`/
#   `comments` are plural. Event.Status is stored LOWERCASE ('published') via
#   HasConversion(v => v.ToString().ToLowerInvariant()); `status = 'published'` matches the canonical
#   EventRepository gate (excludes Draft/Cancelled/Completed). A public post is `is_published = true`
#   (bool column) — the gate used by the feed, search, and every PostRepository query; NOT
#   `published_at IS NOT NULL` (which both misses and leaks posts). A comment inherits its parent
#   post's visibility, so the JOIN also requires p.is_published = true.
PUBLIC_QUERIES = {
    "departments": "SELECT id, name, subtitle, description, constitution FROM departments",
    "events": ("SELECT id, title, short_description, description, target_audience, "
               "speaker_name, community_id, status, start_at FROM events WHERE status = 'published'"),
    "posts": ("SELECT id, title, text, markdown, community_id, deleted_at, is_published "
              "FROM post WHERE deleted_at IS NULL AND is_published = true"),
    "comments": ("SELECT c.id, c.body, c.post_id, p.community_id, c.deleted_at "
                 "FROM comments c JOIN post p ON p.id = c.post_id "
                 "WHERE c.deleted_at IS NULL AND p.deleted_at IS NULL AND p.is_published = true"),
}


def postgres_rows(dsn):
    """Production provider: read the public tables into the build_docs shape. Each table is
    queried INDEPENDENTLY (autocommit) so a schema drift in one source degrades to the others
    instead of zeroing the whole index (the VM smoke-test failure mode). Uses psycopg
    (imported here so unit tests need no DB driver)."""
    import psycopg
    from psycopg.rows import dict_row
    out = {}
    with psycopg.connect(dsn, autocommit=True) as conn:
        for key, sql in PUBLIC_QUERIES.items():
            try:
                with conn.cursor(row_factory=dict_row) as cur:
                    cur.execute(sql)
                    out[key] = cur.fetchall()
            except Exception as ex:                      # one bad table must not zero the index
                print(f"[rag] ETL: table '{key}' skipped: {ex}", flush=True)
                out[key] = []
    return out
