"""FastAPI sidecar: POST /chat (SSE), GET /health, POST /reindex. Streams tokens as the
model generates (fast perceived latency), then a final `done` event with citation links.
Any generation failure emits an `error` event so the .NET caller falls back to rule-based.

Serving hardening (spec NOW-3): a semantic answer cache short-circuits repeats (no model
call); a single-flight lock serializes generation so two requests never contend for the
4 vCPUs / OOM the swap-0 box; an injectable reranker shrinks the prompt before generation.

Access control: /chat + /reindex require `Authorization: Bearer <RAG_API_KEY>` when
RAG_API_KEY is set (empty = disabled, the prior open-by-default behavior -- local dev/tests
don't need to set it). /health stays unauthenticated (orchestrator/LB probes)."""
import json
import threading
import time
from collections import defaultdict

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from service.config import RagConfig
from service.llm import Streamer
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


def create_app(store=None, stream_fn=None, cfg: RagConfig = None, row_provider=None,
               reranker=None, cache=None, embed_fns=None):
    cfg = cfg or RagConfig()
    app = FastAPI(title="Atlanty RAG sidecar")
    state = {"store": store, "streamer": Streamer(stream_fn) if stream_fn else None,
             "reranker": reranker, "cache": cache}
    gen_lock = threading.Lock()          # single-flight: one generation at a time (4 vCPU / swap-0)
    limiter = _RateLimiter(cfg.rate_limit_per_min)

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

    @app.get("/health")
    def health():
        st = state["store"]
        ok = st is not None and state["streamer"] is not None
        return {"status": "ok" if ok else "loading", "model": cfg.model_key,
                "chunks": len(st) if st is not None else 0,
                "cache": (len(state["cache"]._entries) if state["cache"] else 0)}

    @app.post("/reindex")
    def reindex(_caller: str = Depends(_authorize)):
        rows = (row_provider or (lambda: {}))()
        state["store"] = build_index(build_docs(rows), embed_fns=embed_fns,
                                     dense_weight=cfg.dense_weight)
        return {"status": "ok", "chunks": len(state["store"])}

    @app.post("/chat")
    def chat(req: ChatRequest, _caller: str = Depends(_authorize)):
        def gen():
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
            except Exception as ex:                       # never 5xx mid-stream; caller falls back
                yield _sse("error", {"message": str(ex)})
        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
