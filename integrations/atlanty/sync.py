"""Atlanty's own sync job: pulls public content from THEIR Postgres (their
schema, via etl.py) and pushes it into the core RAG service's public
ingestion API with THEIR tenant API key. This is what "customers integrate
into us" looks like in code -- this script is Atlanty-specific and is meant
to run wherever Atlanty runs it (their own cron/worker), calling the
product's public HTTP API from the outside, not living inside service/.

Run: RAG_PG_DSN=... RAG_BASE_URL=https://rag.example.com RAG_TENANT_KEY=... \
     python -m integrations.atlanty.sync
"""
import os

import httpx

from integrations.atlanty.etl import build_docs, postgres_rows


def sync_once(pg_dsn: str, base_url: str, tenant_key: str, timeout: float = 60.0) -> dict:
    rows = postgres_rows(pg_dsn)
    docs = build_docs(rows)
    resp = httpx.post(
        f"{base_url.rstrip('/')}/documents",
        json={"documents": docs},
        headers={"Authorization": f"Bearer {tenant_key}"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def main():
    pg_dsn = os.environ["RAG_PG_DSN"]
    base_url = os.environ["RAG_BASE_URL"]
    tenant_key = os.environ["RAG_TENANT_KEY"]
    result = sync_once(pg_dsn, base_url, tenant_key)
    print(f"[atlanty-sync] pushed -> {result}", flush=True)


if __name__ == "__main__":
    main()
