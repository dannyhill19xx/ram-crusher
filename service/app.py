"""FastAPI sidecar: POST /chat (SSE), GET /health, POST /reindex. Streams tokens as the
model generates (fast perceived latency), then a final `done` event with citation links.
Any generation failure emits an `error` event so the .NET caller falls back to rule-based.

Serving hardening (spec NOW-3): a semantic answer cache short-circuits repeats (no model
call); a single-flight lock serializes generation so two requests never contend for the
4 vCPUs / OOM the swap-0 box; an injectable reranker shrinks the prompt before generation.

Access control: /chat + /reindex require `Authorization: Bearer <RAG_API_KEY>` when
RAG_API_KEY is set (empty = disabled, the prior open-by-default behavior -- local dev/tests
don't need to set it). /health, /status and /dashboard stay unauthenticated (orchestrator/LB
probes and ops monitoring tooling that isn't handed the caller's API key)."""
import json
import threading
import time
from collections import defaultdict

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from service.config import RagConfig
from service.llm import Streamer
from service.metrics import Metrics
from service.rag import SYSTEM_PROMPT, retrieve_and_pack, build_index
from service.etl import build_docs


class ChatRequest(BaseModel):
    question: str
    domain: list[str] = []
    fresh: bool = False
    max_tokens: int | None = None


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


def create_app(store=None, stream_fn=None, cfg: RagConfig = None, row_provider=None,
               doc_provider=None, reranker=None, cache=None, embed_fns=None):
    cfg = cfg or RagConfig()
    app = FastAPI(title="Atlanty RAG sidecar")
    state = {"store": store, "streamer": Streamer(stream_fn) if stream_fn else None,
             "reranker": reranker, "cache": cache}
    gen_lock = threading.Lock()          # single-flight: one generation at a time (4 vCPU / swap-0)
    limiter = _RateLimiter(cfg.rate_limit_per_min)
    metrics = Metrics()

    def _authorize(authorization: str | None = Header(default=None)):
        """FastAPI dependency: enforce Bearer auth (if RAG_API_KEY set) + rate limit.
        Returns the caller's identity (the key, or "anonymous" when auth is disabled)
        so the rate limiter can bucket per-caller instead of globally."""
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
        return caller

    def _health_info():
        st = state["store"]
        ok = st is not None and state["streamer"] is not None
        return {"status": "ok" if ok else "loading", "model": cfg.model_key,
                "chunks": len(st) if st is not None else 0,
                "cache": (len(state["cache"]._entries) if state["cache"] else 0)}

    @app.get("/health")
    def health():
        return _health_info()

    @app.get("/status")
    def status():
        """Ops view: /health's index/model info plus live request metrics
        (uptime, cache hit rate, error count, avg latency) -- the piece that
        was previously invisible without tailing logs."""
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
        return _DASHBOARD_HTML.format(title="Atlanty RAG sidecar — status", tiles=tiles)

    @app.post("/reindex")
    def reindex(_caller: str = Depends(_authorize)):
        if doc_provider is not None:
            docs = doc_provider()
        else:
            rows = (row_provider or (lambda: {}))()
            docs = build_docs(rows)
        state["store"] = build_index(docs, embed_fns=embed_fns, dense_weight=cfg.dense_weight)
        return {"status": "ok", "chunks": len(state["store"])}

    @app.post("/chat")
    def chat(req: ChatRequest, _caller: str = Depends(_authorize)):
        def gen():
            t0 = time.perf_counter()
            cache = state["cache"]
            # Cache is scoped by domain[] (never serve a D1 answer to a D2 query) and is
            # DISABLED for fresh=true (time-sensitive queries must not be cached).
            scope = "|".join(sorted(req.domain or []))
            use_cache = cache is not None and not req.fresh
            # 1) semantic answer cache — a hit skips retrieval + prefill + decode entirely.
            if use_cache:
                hit = cache.get(req.question, scope=scope)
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
                        state["store"], req.question, req.domain, req.fresh,
                        cfg.rag_context_tokens, reranker=state["reranker"],
                        retrieve_k=cfg.retrieve_k, rerank_top=cfg.rerank_top,
                        rerank_min_score=cfg.rerank_min_score)
                    parts = []
                    for delta in state["streamer"].stream(
                            SYSTEM_PROMPT, context, req.question, req.max_tokens or cfg.max_tokens):
                        parts.append(delta)
                        yield _sse("token", {"delta": delta})
                    yield _sse("done", {"links": links, "cached": False})
                answer = "".join(parts).strip()
                # Only cache GOOD answers — never an empty reply or an abstain ("no info"),
                # so a transient bad answer isn't served to future users.
                if use_cache and len(answer) >= 3 and "нет информации" not in answer.lower():
                    cache.put(req.question, answer, links, scope=scope)
                metrics.record(cached=False, error=False, latency_s=time.perf_counter() - t0)
            except Exception as ex:                       # never 5xx mid-stream; caller falls back
                yield _sse("error", {"message": str(ex)})
                metrics.record(cached=False, error=True, latency_s=time.perf_counter() - t0)
        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
