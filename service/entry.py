"""Production ASGI entry: build the index from Postgres and wire the real llama.cpp streamer.
Served by uvicorn (see Dockerfile.rag). All tunables via RAG_* env (service/config.py)."""
from service.app import create_app
from service.config import RagConfig
from service.etl import build_docs, postgres_rows
from service.llm import make_stream_fn
from service.rag import build_index

_cfg = RagConfig()
_rows = postgres_rows(_cfg.pg_dsn) if _cfg.pg_dsn else {}
_store = build_index(build_docs(_rows))
app = create_app(store=_store, stream_fn=make_stream_fn(cfg=_cfg), cfg=_cfg,
                 row_provider=(lambda: postgres_rows(_cfg.pg_dsn)) if _cfg.pg_dsn else None)
