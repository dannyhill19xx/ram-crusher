"""Production ASGI entry: build the index from Postgres, wire the real llama.cpp streamer,
reranker, hybrid dense embedder and semantic cache, and WARM the model. Served by uvicorn
(see Dockerfile.rag). All tunables via RAG_* env (service/config.py). Optional components
(reranker / dense embedder / cache) degrade gracefully to None if their libs are unavailable."""
from service.app import create_app
from service.config import RagConfig
from service.etl import build_docs, postgres_rows
from service.llm import make_stream_fn
from service.rag import build_index
from service.rerank import make_reranker
from service.cache import make_cache
from service.embed import make_embedder
from service.vault import read_vault

_cfg = RagConfig()


def _try(factory, label):
    try:
        return factory()
    except Exception as ex:                      # missing optional dep / model -> degrade, don't crash
        print(f"[rag] {label} unavailable, continuing without it: {ex}", flush=True)
        return None


# ONE shared embedder for hybrid dense retrieval + the semantic cache (saves RAM).
_embed = _try(lambda: make_embedder(_cfg.embed_model), "embedder") if _cfg.hybrid else None
_doc_embed, _query_embed = _embed if _embed else (None, None)
_embed_fns = (_doc_embed, _query_embed) if _doc_embed else None

# Corpus source: a markdown/Obsidian vault (RAG_VAULT_DIR set) takes precedence over
# Postgres -- lets a deployment run without a database. Degrade to an empty index if the
# configured source is unreachable at boot (container stays up; /reindex repopulates once
# it's back) — never crash-loop the sidecar on a transient DB/filesystem hiccup.
if _cfg.vault_dir:
    _docs = _try(lambda: read_vault(_cfg.vault_dir), "markdown vault") or []
    _doc_provider = lambda: read_vault(_cfg.vault_dir)
    _row_provider = None
else:
    _rows = (_try(lambda: postgres_rows(_cfg.pg_dsn), "postgres index") if _cfg.pg_dsn else {}) or {}
    _docs = build_docs(_rows)
    _doc_provider = None
    _row_provider = (lambda: postgres_rows(_cfg.pg_dsn)) if _cfg.pg_dsn else None
_store = build_index(_docs, embed_fns=_embed_fns, dense_weight=_cfg.dense_weight)
_stream = make_stream_fn(cfg=_cfg)

# Warm: fault in the mmap'd weights + stabilize kernel selection so the FIRST real request
# is not cold (spec NOW-3). Cheap and one-time.
for _ in _stream("Разогрев модели.", "", "Разогрев.", 4):
    pass

# Cache reuses the shared query embedder if available (else builds its own).
_cache = _try(lambda: make_cache(injected=_query_embed, threshold=_cfg.cache_threshold)
              if _query_embed else make_cache(threshold=_cfg.cache_threshold), "semantic cache")

app = create_app(
    store=_store, stream_fn=_stream, cfg=_cfg,
    row_provider=_row_provider, doc_provider=_doc_provider,
    reranker=(_try(make_reranker, "reranker") if _cfg.rerank_enabled else None),
    cache=_cache, embed_fns=_embed_fns,
)
