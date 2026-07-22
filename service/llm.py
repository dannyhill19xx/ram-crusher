"""Streaming generation seam. Streamer wraps any stream_fn(system, context, question, max_tokens)
-> Iterable[str] so the FastAPI app is testable with a fake and the GENERATION BACKEND is
swappable. All backends use CHAT COMPLETION with role-separated messages so the model's own chat
template (ChatML for Qwen/RuadaptQwen3) is applied — a plain-text prompt through raw completion
leaks the system prompt into the answer and loops (VM smoke-test findings). Backends
(RAG_LLM_BACKEND): inproc (llama-cpp-python) | llama-server (native C++ /v1/chat/completions) |
ollama (Go /api/chat)."""
import json


def _messages(system, context, question):
    """system rules + retrieved context as the SYSTEM turn (grounding), the question as USER.
    The label here is deliberately generic (no domain/tenant wording) -- domain framing, if a
    tenant wants any, belongs in their own system_prompt (service/tenant.py), not here."""
    sys = system if not context else f"{system}\n\nКонтекст:\n{context}"
    return [{"role": "system", "content": sys}, {"role": "user", "content": question}]


class Streamer:
    def __init__(self, stream_fn):
        self._fn = stream_fn

    def stream(self, system, context, question, max_tokens):
        for delta in self._fn(system, context, question, max_tokens):
            if delta:
                yield delta


def parse_sse_data(line):
    """Extract the JSON object from an SSE `data:` line; None for other/keepalive/[DONE] lines."""
    line = (line or "").strip()
    if not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except Exception:
        return None


def make_stream_fn(injected=None, cfg=None):
    """Return a stream_fn. `injected` wins (tests/custom). Else dispatch on cfg.llm_backend."""
    if injected is not None:
        return injected
    backend = getattr(cfg, "llm_backend", "inproc")
    if backend == "llama-server":
        return _llama_server_stream_fn(cfg)
    if backend == "ollama":
        return _ollama_stream_fn(cfg)
    return _inproc_stream_fn(cfg)


def _inproc_stream_fn(cfg):
    from llama_cpp import Llama
    draft = None
    if getattr(cfg, "prompt_lookup_tokens", 0):
        try:
            from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
            draft = LlamaPromptLookupDecoding(num_pred_tokens=cfg.prompt_lookup_tokens)
        except Exception as ex:
            print(f"[rag] prompt-lookup unavailable, plain decode: {ex}", flush=True)
    llm = Llama(model_path=cfg.model_path, n_ctx=cfg.n_ctx, n_threads=cfg.threads,
                n_threads_batch=getattr(cfg, "threads_batch", cfg.threads),
                chat_format=(getattr(cfg, "chat_format", "chatml") or None),
                draft_model=draft, logits_all=False, verbose=False)

    def _fn(system, context, question, max_tokens):
        for chunk in llm.create_chat_completion(
                messages=_messages(system, context, question), max_tokens=max_tokens,
                temperature=0.2, top_p=0.9, repeat_penalty=1.1, stream=True):
            piece = chunk["choices"][0].get("delta", {}).get("content")
            if piece:
                yield piece
    return _fn


def _llama_server_stream_fn(cfg):
    """Native llama.cpp server, OpenAI-compatible /v1/chat/completions (server applies the
    model's chat template). cache_prompt reuses the static prefix KV across requests server-side."""
    import httpx
    url = cfg.llm_url.rstrip("/") + "/v1/chat/completions"

    def _fn(system, context, question, max_tokens):
        body = {"messages": _messages(system, context, question), "max_tokens": max_tokens,
                "temperature": 0.2, "top_p": 0.9, "stream": True, "cache_prompt": True}
        with httpx.stream("POST", url, json=body, timeout=600.0) as r:
            for line in r.iter_lines():
                d = parse_sse_data(line)
                if d is None:
                    continue
                try:
                    piece = d["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, TypeError):
                    piece = None
                if piece:
                    yield piece
    return _fn


def _ollama_stream_fn(cfg):
    """Ollama (Go) /api/chat (NDJSON: one JSON object per line; applies the model template)."""
    import httpx
    url = cfg.llm_url.rstrip("/") + "/api/chat"

    def _fn(system, context, question, max_tokens):
        body = {"model": getattr(cfg, "ollama_model", cfg.model_key),
                "messages": _messages(system, context, question), "stream": True,
                "options": {"num_predict": max_tokens, "temperature": 0.2, "top_p": 0.9}}
        with httpx.stream("POST", url, json=body, timeout=600.0) as r:
            for line in r.iter_lines():
                line = (line or "").strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                piece = (d.get("message") or {}).get("content")
                if piece:
                    yield piece
                if d.get("done"):
                    break
    return _fn
