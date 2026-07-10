"""Streaming generation seam. Streamer wraps any stream_fn(prompt, max_tokens)->Iterable[str]
so the FastAPI app is testable with a fake and the GENERATION BACKEND is swappable without
touching the app/SSE/cache/rerank path. Backends (RAG_LLM_BACKEND):
  - inproc       : llama-cpp-python in-process (default; loads the model into THIS process)
  - llama-server : HTTP stream to a native llama.cpp server (/completion) — same engine, model
                   isolated in a separate C++ process; native prompt-cache/slots/concurrency
  - ollama       : HTTP stream to Ollama (Go) /api/generate — same ggml engine, managed process
The backend choice does NOT change token throughput (llama.cpp/CPU is the wall); it changes
where the model RAM lives + serving robustness. See docs/optimization/*server-backend*."""
import json

# Stops: Qwen chat markers + role turns that otherwise let a small model ramble / code-switch.
_STOPS = ["<|im_end|>", "<|im_start|>", "</s>", "\nВопрос:", "\nuser", "\nassistant", "\nQuestion:"]


class Streamer:
    def __init__(self, stream_fn):
        self._fn = stream_fn

    def stream(self, prompt, max_tokens):
        for delta in self._fn(prompt, max_tokens):
            if delta:
                yield delta


def parse_sse_data(line):
    """Extract the JSON object from an SSE `data:` line; None for other/keepalive/[DONE] lines.
    (llama-server /completion streams `data: {json}` chunks.)"""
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
    # Prompt-lookup (n-gram) decoding: lossless, RAG-apt; 0 disables (default; CPU-uncertain).
    draft = None
    if getattr(cfg, "prompt_lookup_tokens", 0):
        try:
            from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
            draft = LlamaPromptLookupDecoding(num_pred_tokens=cfg.prompt_lookup_tokens)
        except Exception as ex:
            print(f"[rag] prompt-lookup unavailable, plain decode: {ex}", flush=True)
    llm = Llama(model_path=cfg.model_path, n_ctx=cfg.n_ctx, n_threads=cfg.threads,
                n_threads_batch=getattr(cfg, "threads_batch", cfg.threads),
                draft_model=draft, logits_all=False, verbose=False)

    def _fn(prompt, max_tokens):
        for chunk in llm(prompt, max_tokens=max_tokens, temperature=0.2, top_p=0.9,
                         repeat_penalty=1.1, stream=True, stop=_STOPS):
            yield chunk["choices"][0]["text"]
    return _fn


def _llama_server_stream_fn(cfg):
    """Stream from a native llama.cpp server's /completion endpoint (same engine, separate
    process). cache_prompt=True reuses the static-prefix KV across requests server-side."""
    import httpx
    url = cfg.llm_url.rstrip("/") + "/completion"

    def _fn(prompt, max_tokens):
        body = {"prompt": prompt, "n_predict": max_tokens, "stream": True,
                "temperature": 0.2, "top_p": 0.9, "repeat_penalty": 1.1,
                "cache_prompt": True, "stop": _STOPS}
        with httpx.stream("POST", url, json=body, timeout=600.0) as r:
            for line in r.iter_lines():
                d = parse_sse_data(line)
                if d is None:
                    continue
                if d.get("content"):
                    yield d["content"]
                if d.get("stop"):
                    break
    return _fn


def _ollama_stream_fn(cfg):
    """Stream from Ollama (Go) /api/generate (NDJSON: one JSON object per line)."""
    import httpx
    url = cfg.llm_url.rstrip("/") + "/api/generate"

    def _fn(prompt, max_tokens):
        body = {"model": getattr(cfg, "ollama_model", cfg.model_key), "prompt": prompt,
                "stream": True, "options": {"num_predict": max_tokens, "temperature": 0.2,
                                            "top_p": 0.9, "repeat_penalty": 1.1, "stop": _STOPS}}
        with httpx.stream("POST", url, json=body, timeout=600.0) as r:
            for line in r.iter_lines():
                line = (line or "").strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("response"):
                    yield d["response"]
                if d.get("done"):
                    break
    return _fn
