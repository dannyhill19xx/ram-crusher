"""Alternative to sync.py: an in-process deployment for Atlanty specifically,
for when running their ETL in the same container as the core service is
preferred over the push-via-HTTP pattern in sync.py. Either way, Atlanty's
schema/persona/intent knowledge lives HERE, composed on top of the generic
service.tenant.Tenant -- never inside service/ itself.

Served by uvicorn: `uvicorn integrations.atlanty.entry:app`."""
import os

from service.app import create_app
from service.config import RagConfig
from service.llm import make_stream_fn
from service.rag import build_index
from service.rerank import make_reranker
from service.cache import make_cache
from service.embed import make_embedder
from service.tenant import Tenant, TenantRegistry

from integrations.atlanty.config import SYSTEM_PROMPT, INTENT_RULES
from integrations.atlanty.etl import build_docs, postgres_rows

_cfg = RagConfig()
_tenant_key = os.environ.get("RAG_TENANT_KEY", "")


def _try(factory, label):
    try:
        return factory()
    except Exception as ex:
        print(f"[atlanty] {label} unavailable, continuing without it: {ex}", flush=True)
        return None


_embed = _try(lambda: make_embedder(_cfg.embed_model), "embedder") if _cfg.hybrid else None
_doc_embed, _query_embed = _embed if _embed else (None, None)
_embed_fns = (_doc_embed, _query_embed) if _doc_embed else None

# Degrade to an empty index if Postgres is unreachable at boot (container stays up;
# a re-sync repopulates once it's back) — never crash-loop on a transient DB hiccup.
_rows = (_try(lambda: postgres_rows(_cfg.pg_dsn), "postgres index") if _cfg.pg_dsn else {}) or {}
_docs = build_docs(_rows)
_store = build_index(_docs, embed_fns=_embed_fns, dense_weight=_cfg.dense_weight)
_stream = make_stream_fn(cfg=_cfg)

for _ in _stream("Разогрев модели.", "", "Разогрев.", 4):   # warm: fault in mmap'd weights
    pass

_cache = _try(lambda: make_cache(injected=_query_embed, threshold=_cfg.cache_threshold)
              if _query_embed else make_cache(threshold=_cfg.cache_threshold), "semantic cache")
_reranker = _try(make_reranker, "reranker") if _cfg.rerank_enabled else None

_tenants = TenantRegistry()
_tenants.register(_tenant_key, Tenant(
    tenant_id="atlanty", store=_store, cache=_cache, reranker=_reranker,
    system_prompt=SYSTEM_PROMPT, intent_rules=INTENT_RULES, dense_weight=_cfg.dense_weight,
))

app = create_app(
    stream_fn=_stream, cfg=_cfg, embed_fns=_embed_fns,
    doc_provider=lambda: build_docs(postgres_rows(_cfg.pg_dsn)) if _cfg.pg_dsn else [],
    tenants=_tenants,
)
