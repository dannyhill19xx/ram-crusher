"""FastAPI sidecar: POST /chat (SSE), GET /health, POST /reindex. Streams tokens as the
model generates (fast perceived latency), then a final `done` event with citation links.
Any generation failure emits an `error` event so the .NET caller falls back to rule-based."""
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from service.config import RagConfig
from service.llm import Streamer
from service.rag import retrieve_and_pack, build_index
from service.etl import build_docs


class ChatRequest(BaseModel):
    question: str
    domain: list[str] = []
    fresh: bool = False
    max_tokens: int | None = None


def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(store=None, stream_fn=None, cfg: RagConfig = None, row_provider=None):
    cfg = cfg or RagConfig()
    app = FastAPI(title="Atlanty RAG sidecar")
    state = {"store": store, "streamer": Streamer(stream_fn) if stream_fn else None}

    @app.get("/health")
    def health():
        st = state["store"]
        ok = st is not None and state["streamer"] is not None
        return {"status": "ok" if ok else "loading", "model": cfg.model_key,
                "chunks": len(st) if st is not None else 0}

    @app.post("/reindex")
    def reindex():
        rows = (row_provider or (lambda: {}))()
        state["store"] = build_index(build_docs(rows))
        return {"status": "ok", "chunks": len(state["store"])}

    @app.post("/chat")
    def chat(req: ChatRequest):
        def gen():
            try:
                prompt, links = retrieve_and_pack(
                    state["store"], req.question, req.domain, req.fresh, cfg.rag_context_tokens)
                for delta in state["streamer"].stream(prompt, req.max_tokens or cfg.max_tokens):
                    yield _sse("token", {"delta": delta})
                yield _sse("done", {"links": links})
            except Exception as ex:                       # never 5xx mid-stream; signal + let caller fall back
                yield _sse("error", {"message": str(ex)})
        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
