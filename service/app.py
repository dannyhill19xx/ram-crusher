"""FastAPI RAG service: POST /chat (SSE), GET /health, POST /documents (generic
ingestion), POST /reindex. Streams tokens as the model generates (fast perceived
latency), then a final `done` event with citation links. Any generation failure
emits an `error` event so the caller can fall back gracefully.

Serving hardening: a semantic answer cache short-circuits repeats (no model
call); a single-flight lock serializes generation so requests never contend for
a small box's CPU/RAM; an injectable reranker shrinks the prompt before
generation.

Multi-tenancy (service/tenant.py): a customer integrates by being registered
as a Tenant and pushing documents to POST /documents with their own API key --
we never reach into a customer's database with knowledge of their schema (that
kind of customer-specific sync, if a customer wants one, lives in
integrations/<customer>/, calling this same public API from the outside, not
living inside this package). Passing a `tenants` registry to create_app()
enables this; omitting it keeps the original single-tenant behavior (one
global store/cache/config, exactly as before) for simple deployments/tests.

Access control: /chat, /documents and /reindex require `Authorization: Bearer
<key>` when auth is configured (RAG_API_KEY in single-tenant mode; the
tenant's own key in multi-tenant mode). /health, /status and /dashboard stay
unauthenticated (orchestrator/LB probes and ops monitoring tooling that isn't
handed a caller's API key)."""
import json
import threading
import time
from collections import defaultdict

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from service.config import RagConfig
from service.llm import Streamer, resolve_budget_unit
from service.metrics import Metrics
from service.rag import retrieve_and_pack, build_index
from service.tenant import DEFAULT_SYSTEM_PROMPT, Tenant, TenantRegistry


class ChatRequest(BaseModel):
    question: str
    domain: list[str] = []
    fresh: bool = False
    max_tokens: int | None = None


class Document(BaseModel):
    text: str
    kind: str | None = None
    ref_id: str | None = None
    domain_id: str | None = None
    title: str | None = None


class IngestRequest(BaseModel):
    documents: list[Document]


def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class _RateLimiter:
    """Fixed-window per-key request counter. Not distributed (in-process only) --
    fine for a single sidecar instance; a multi-instance deployment needs a shared
    store (Redis) instead, out of scope for this single-box product."""
    def __init__(self, per_min: int):
        self.per_min = per_min
        self._windows = defaultdict(lambda: (0, 0))   # key -> (window_start_epoch_min, count)

    def allow(self, key: str) -> bool:
        if self.per_min <= 0:
            return True
        now_min = int(time.time() // 60)
        window_start, count = self._windows[key]
        if window_start != now_min:
            window_start, count = now_min, 0
        count += 1
        self._windows[key] = (window_start, count)
        return count <= self.per_min


_DASHBOARD_HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, sans-serif; background: #14151a; color: #e6e6e6;
         margin: 0; padding: 2.5rem; }}
  h1 {{ font-size: 1.25rem; font-weight: 600; margin: 0 0 1.5rem; color: #f2a154; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
           gap: 1rem; max-width: 900px; }}
  .tile {{ background: #1c1e26; border: 1px solid #2c2f3a; border-radius: 10px; padding: 1rem 1.2rem; }}
  .tile .label {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: #8a8f9c; }}
  .tile .value {{ font-size: 1.6rem; font-weight: 600; margin-top: 0.3rem; }}
  .ok {{ color: #6bcf7f; }} .warn {{ color: #f2a154; }} .bad {{ color: #e05c5c; }}
  .refresh {{ font-size: 0.75rem; color: #8a8f9c; margin-top: 2rem; }}
</style></head>
<body>
<h1>{title}</h1>
<div class="grid">{tiles}</div>
<div class="refresh">auto-refreshes every 5s</div>
<script>setTimeout(() => location.reload(), 5000);</script>
</body></html>"""


def _tile(label, value, cls=""):
    return f'<div class="tile"><div class="label">{label}</div><div class="value {cls}">{value}</div></div>'


def create_app(store=None, stream_fn=None, cfg: RagConfig = None, doc_provider=None,
               reranker=None, cache=None, embed_fns=None, tenants: TenantRegistry = None,
               system_prompt: str = None, intent_rules=()):
    cfg = cfg or RagConfig()
    system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
    app = FastAPI(title="RAM Crusher RAG service")
    # Single-tenant state (used when `tenants` is not given -- back-compat with
    # simple single-customer deployments and every pre-multi-tenancy test).
    state = {"store": store, "streamer": Streamer(stream_fn) if stream_fn else None,
             "reranker": reranker, "cache": cache}
    # Resolve the retrieval budget's UNIT once at startup (a vocab-only tokenizer load, ~1s)
    # rather than per request. Tests that inject a fake stream_fn get the cheap word/ratio
    # path automatically, since resolve_budget_unit only loads a tokenizer when cfg names a
    # readable model_path.
    _budget_token_fn, _budget_tokens_per_word = resolve_budget_unit(cfg)
    gen_lock = threading.Lock()          # single-flight: one generation at a time (4 vCPU / swap-0)
    limiter = _RateLimiter(cfg.rate_limit_per_min)
    metrics = Metrics()

    def _authorize(authorization: str | None = Header(default=None)):
        """FastAPI dependency: enforce Bearer auth + rate limit. Returns
        (tenant_or_None, caller_id). In multi-tenant mode (`tenants` given)
        the bearer token IS the tenant's own API key, resolved to their
        isolated store/cache/config -- unknown key -> 401, no anonymous
        fallback (every tenant must have a key). In single-tenant mode,
        behavior is unchanged from before: RAG_API_KEY empty = auth disabled."""
        if tenants is not None:
            if not authorization or not authorization.startswith("Bearer "):
                raise HTTPException(status_code=401, detail="missing bearer token")
            token = authorization[len("Bearer "):]
            tenant = tenants.resolve(token)
            if tenant is None:
                raise HTTPException(status_code=401, detail="unknown API key")
            if not limiter.allow(token):
                raise HTTPException(status_code=429, detail="rate limit exceeded")
            return tenant, token
        if not cfg.api_key:
            caller = "anonymous"
        else:
            if not authorization or not authorization.startswith("Bearer "):
                raise HTTPException(status_code=401, detail="missing bearer token")
            token = authorization[len("Bearer "):]
            if token != cfg.api_key:
                raise HTTPException(status_code=401, detail="invalid bearer token")
            caller = token
        if not limiter.allow(caller):
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        return None, caller

    def _ctx(tenant: Tenant | None):
        """Resolve the effective (store, cache, reranker, system_prompt,
        intent_rules, dense_weight) for this request -- the tenant's own, or
        the single-tenant globals when not in multi-tenant mode."""
        if tenant is not None:
            return (tenant.store, tenant.cache, tenant.reranker, tenant.system_prompt,
                    tenant.intent_rules, tenant.dense_weight)
        return (state["store"], state["cache"], state["reranker"], system_prompt,
                intent_rules, cfg.dense_weight)

    def _health_info():
        st = state["store"]
        ok = st is not None and state["streamer"] is not None
        return {"status": "ok" if ok else "loading", "model": cfg.model_key,
                "chunks": len(st) if st is not None else 0,
                "cache": (len(state["cache"]._entries) if state["cache"] else 0),
                "tenants": len(tenants) if tenants is not None else None}

    @app.get("/health")
    def health():
        return _health_info()

    @app.get("/status")
    def status():
        """Ops view: /health's index/model info plus live request metrics
        (uptime, cache hit rate, error count, avg latency) -- aggregated
        across all tenants in multi-tenant mode."""
        return {**_health_info(), **metrics.snapshot()}

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        s = status()
        status_cls = "ok" if s["status"] == "ok" else "warn"
        err_cls = "bad" if s["errors"] else "ok"
        tiles = "".join([
            _tile("Status", s["status"], status_cls),
            _tile("Model", s["model"]),
            _tile("Chunks indexed", s["chunks"]),
            _tile("Uptime (s)", s["uptime_s"]),
            _tile("Total requests", s["total_requests"]),
            _tile("Cache hit rate", s["cache_hit_rate"] if s["cache_hit_rate"] is not None else "—"),
            _tile("Cached answers", s["cache"]),
            _tile("Errors", s["errors"], err_cls),
            _tile("Avg latency (s)", s["avg_latency_s"] if s["avg_latency_s"] is not None else "—"),
        ])
        return _DASHBOARD_HTML.format(title="RAM Crusher RAG service — status", tiles=tiles)

    @app.post("/documents")
    def ingest(req: IngestRequest, auth: tuple = Depends(_authorize)):
        """Generic ingestion: push documents in, in the engine's own shape
        (kind/ref_id/domain_id/title/text). This is the integration surface —
        a customer syncs their own data source into their tenant by calling
        this endpoint with their own API key; we never need to know their
        schema. Appends to the existing index (or creates one on first push)."""
        tenant, _ = auth
        docs = [d.model_dump() for d in req.documents]
        if tenant is not None:
            if tenant.store is None:
                tenant.store = build_index([], embed_fns=embed_fns, dense_weight=tenant.dense_weight,
                                             dense_abstain_floor=cfg.dense_abstain_floor)
            tenant.store.ingest_docs(docs)
            return {"status": "ok", "chunks": len(tenant.store)}
        if state["store"] is None:
            state["store"] = build_index([], embed_fns=embed_fns, dense_weight=cfg.dense_weight,
                                        dense_abstain_floor=cfg.dense_abstain_floor)
        state["store"].ingest_docs(docs)
        return {"status": "ok", "chunks": len(state["store"])}

    @app.post("/reindex")
    def reindex(auth: tuple = Depends(_authorize)):
        """Rebuild the index from `doc_provider` (a generic, already-doc-shaped
        source, e.g. service/vault.py's markdown reader) -- if none is
        configured, this just resets to an empty index. For most customers,
        POST /documents (push, incremental) is the intended integration path;
        /reindex is a secondary "pull and rebuild from a configured generic
        source" mechanism, never customer-schema-aware."""
        tenant, _ = auth
        docs = doc_provider() if doc_provider is not None else []
        dense_weight = tenant.dense_weight if tenant is not None else cfg.dense_weight
        new_store = build_index(docs, embed_fns=embed_fns, dense_weight=dense_weight,
                                dense_abstain_floor=cfg.dense_abstain_floor)
        if tenant is not None:
            tenant.store = new_store
        else:
            state["store"] = new_store
        return {"status": "ok", "chunks": len(new_store)}

    @app.post("/chat")
    def chat(req: ChatRequest, auth: tuple = Depends(_authorize)):
        tenant, _ = auth
        tenant_store, tenant_cache, tenant_reranker, tenant_prompt, tenant_intent, _ = _ctx(tenant)

        def gen():
            t0 = time.perf_counter()
            # Cache is scoped by domain[] (never serve a D1 answer to a D2 query) and is
            # DISABLED for fresh=true (time-sensitive queries must not be cached).
            scope = "|".join(sorted(req.domain or []))
            use_cache = tenant_cache is not None and not req.fresh
            # 1) semantic answer cache — a hit skips retrieval + prefill + decode entirely.
            if use_cache:
                hit = tenant_cache.get(req.question, scope=scope)
                if hit is not None:
                    answer, links = hit
                    yield _sse("token", {"delta": answer})
                    yield _sse("done", {"links": links, "cached": True})
                    metrics.record(cached=True, error=False, latency_s=time.perf_counter() - t0)
                    return
            # 2) miss -> serialize generation (single-flight) so only one prefill/decode runs.
            try:
                with gen_lock:
                    context, links = retrieve_and_pack(
                        tenant_store, req.question, req.domain, req.fresh,
                        cfg.rag_context_tokens, reranker=tenant_reranker,
                        retrieve_k=cfg.retrieve_k, rerank_top=cfg.rerank_top,
                        rerank_min_score=cfg.rerank_min_score, intent_rules=tenant_intent,
                        token_count_fn=_budget_token_fn,
                        tokens_per_word=_budget_tokens_per_word)
                    parts = []
                    for delta in state["streamer"].stream(
                            tenant_prompt, context, req.question, req.max_tokens or cfg.max_tokens):
                        parts.append(delta)
                        yield _sse("token", {"delta": delta})
                    yield _sse("done", {"links": links, "cached": False})
                answer = "".join(parts).strip()
                # Only cache GOOD answers — never an empty reply or an abstain ("no info"),
                # so a transient bad answer isn't served to future users.
                if use_cache and len(answer) >= 3 and "нет информации" not in answer.lower():
                    tenant_cache.put(req.question, answer, links, scope=scope)
                metrics.record(cached=False, error=False, latency_s=time.perf_counter() - t0)
            except Exception as ex:                       # never 5xx mid-stream; caller falls back
                yield _sse("error", {"message": str(ex)})
                metrics.record(cached=False, error=True, latency_s=time.perf_counter() - t0)
        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
