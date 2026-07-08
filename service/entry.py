"""Production ASGI entry: build the index from Postgres, wire the real llama.cpp streamer,
reranker and semantic cache, and WARM the model. Served by uvicorn (see Dockerfile.rag).
All tunables via RAG_* env (service/config.py). Optional components (reranker/cache)
degrade gracefully to None if their libs are unavailable."""
from service.app import create_app
from service.config import RagConfig
from service.etl import build_docs, postgres_rows
from service.llm import make_stream_fn
from service.rag import build_index
from service.rerank import make_reranker
from service.cache import make_cache

_cfg = RagConfig()


def _try(factory, label):
    try:
        return factory()
    except Exception as ex:                      # missing optional dep / model -> degrade, don't crash
        print(f"[rag] {label} unavailable, continuing without it: {ex}", flush=True)
        return None


_rows = postgres_rows(_cfg.pg_dsn) if _cfg.pg_dsn else {}
_store = build_index(build_docs(_rows))
_stream = make_stream_fn(cfg=_cfg)

# Warm: fault in the mmap'd weights + stabilize kernel selection so the FIRST real request
# is not cold (spec NOW-3). Cheap and one-time.
for _ in _stream("Разогрев модели.", 4):
    pass

app = create_app(
    store=_store, stream_fn=_stream, cfg=_cfg,
    row_provider=(lambda: postgres_rows(_cfg.pg_dsn)) if _cfg.pg_dsn else None,
    reranker=_try(make_reranker, "reranker"),
    cache=_try(lambda: make_cache(threshold=_cfg.cache_threshold), "semantic cache"),
)
