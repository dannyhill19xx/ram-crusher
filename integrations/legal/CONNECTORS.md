# Writing a document-source connector (DMS / DB)

The appliance ingests documents through a **connector**: any object with `name` and
`ingest() -> [doc]`, where a doc is the neutral shape `{kind, ref_id, domain_id, title, text, page?}`.
The core and analysis stay domain-agnostic; the customer-specific part is one small adapter.

Ready today: `FolderConnector` (folder / SMB share) and a generic `SqlConnector`.

## Connecting to their DMS/DB (at discovery)
Most DMS/DB sources need only a query + a row→doc mapping via `SqlConnector`:

```python
from integrations.legal.connectors import SqlConnector, load_docs

def to_doc(row):
    if row["status"] != "active":        # ACL: never index non-public / archived rows
        return None
    return {"kind": "contract", "ref_id": f"dms:{row['id']}", "domain_id": row["dept"],
            "title": row["name"], "text": row["body"]}

conn = SqlConnector(
    dsn="postgresql://user:pass@host/db",           # or a sqlite path
    query="SELECT id, name, body, dept, status FROM documents",
    to_doc=to_doc, driver="postgres")
docs = load_docs(conn)                               # -> feed to the index / analyze_document
```

Discovery checklist (what we need from them):
1. **Where documents live** — DB (which? Postgres/MSSQL/1C/…), DMS API, file share.
2. **Schema / query** — table(s), columns for title/body/id, and the metadata to keep (тип, отдел, даты).
3. **ACL rule** — which rows are indexable (status/published/visibility) → the `to_doc` gate.
4. **Binary content** — if bodies are PDF/DOCX blobs, extract via `service.documents` before mapping.
5. **Auth + network** — credentials, host reachability from the appliance (all inside their contour).

For a non-SQL DMS, write a small class with the same `ingest()` contract (mirror `integrations/atlanty`).
Nothing in the core changes.
