"""Document-source connectors for the legal appliance (integration seam).

A connector turns SOME customer source into the neutral doc shape the index/analysis consume. The
real connector to their DMS/DB is written at discovery time (we don't have their schema yet), so this
module ships the interface + two ready pieces:

- FolderConnector  — a directory / mounted SMB share of files (works today).
- SqlConnector     — a GENERIC SQL example: give it a DSN, a query, and a row->doc mapping; the
                     mapping (which columns, which are public) is the only customer-specific part,
                     filled in during discovery. `to_doc` may return None to DROP a row (ACL gate).

Mirrors integrations/atlanty (their Postgres vertical) so a new customer connector is a small,
isolated adapter with no core changes. See CONNECTORS.md.
"""
import os
from typing import Callable, List, Optional, Protocol

Doc = dict


class Connector(Protocol):
    name: str
    def ingest(self) -> List[Doc]: ...


class FolderConnector:
    name = "folder"

    def __init__(self, root: str, exts=(".pdf", ".docx", ".txt", ".md"), domain: str = ""):
        self.root, self.exts, self.domain = root, tuple(exts), domain

    def ingest(self) -> List[Doc]:
        from service.documents import ingest_document
        docs: List[Doc] = []
        if not os.path.isdir(self.root):
            return docs
        for dirpath, _dirs, files in os.walk(self.root):
            for f in sorted(files):
                if f.lower().endswith(self.exts):
                    try:
                        docs.extend(ingest_document(os.path.join(dirpath, f), domain=self.domain))
                    except Exception:
                        continue                       # one bad file must not stop ingestion
        return docs


class SqlConnector:
    name = "sql"

    def __init__(self, dsn: str, query: str, to_doc: Callable[[dict], Optional[Doc]],
                 driver: str = "sqlite"):
        self.dsn, self.query, self.to_doc, self.driver = dsn, query, to_doc, driver

    def _rows(self) -> List[dict]:
        if self.driver == "sqlite":
            import sqlite3
            conn = sqlite3.connect(self.dsn)
            conn.row_factory = sqlite3.Row
            try:
                return [dict(r) for r in conn.execute(self.query).fetchall()]
            finally:
                conn.close()
        if self.driver in ("postgres", "postgresql"):
            import psycopg                              # lazy: only if a PG source is used
            from psycopg.rows import dict_row
            with psycopg.connect(self.dsn, autocommit=True) as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    cur.execute(self.query)
                    return list(cur.fetchall())
        raise ValueError(f"unsupported driver: {self.driver}")

    def ingest(self) -> List[Doc]:
        out: List[Doc] = []
        for row in self._rows():
            doc = self.to_doc(row)                     # None -> skip (ACL / not-public)
            if doc and doc.get("text"):
                out.append(doc)
        return out


def load_docs(connector: Connector) -> List[Doc]:
    return list(connector.ingest())
