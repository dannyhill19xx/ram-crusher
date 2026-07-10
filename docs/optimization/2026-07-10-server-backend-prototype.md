# Prototype: native inference server backend (llama-server / Ollama) behind the RAG (2026-07-10)

**Question:** "what if we use Go for streaming?" → the honest reframe (see the chat / speedup plan):
the streaming-layer language does **not** change token throughput — llama.cpp (C++/CPU) is the
wall (measured 6–8 tok/s decode, prefill-bound TTFT). Go's real, modest wins are RAM/lifecycle
isolation and connection concurrency. The pragmatic way to get those **without** rewriting our
tested Python RAG core is to move only the **inference** into a native server behind the app.

## What was built
A swappable generation backend in `service/llm.py` (`RAG_LLM_BACKEND`), same `stream_fn` interface
so the app/SSE/cache/rerank/single-flight path is unchanged:
- `inproc` (default) — `llama-cpp-python` in this process (loads the model INTO Python).
- `llama-server` — HTTP stream to the native C++ `llama.cpp` server (`/completion`, `cache_prompt=true`).
- `ollama` — HTTP stream to Ollama (Go) `/api/generate` (NDJSON). Ollama is itself Go over the same ggml engine.

Config: `RAG_LLM_BACKEND` · `RAG_LLM_URL` · `RAG_OLLAMA_MODEL`. Unit-tested SSE parser + injected-backend seam.

## Measured (prototype, `spike/server_backend_proto.py`, native `llama-server` + Qwen2.5-3B-Q4)
```
answer (RU, grounded): "Митап состоится в четверг в 19:00. Спикер — Анна Иванова."
TTFT: 2.1 s    decode: 12.8 tok/s     (same engine; ≥ the in-process bench, no loss)
RAM:  python client = 40 MB     |     llama-server (model) = 3416 MB
```
Contrast: with `inproc` the Python process itself carries the ~2–3 GB model + llama_cpp. With the
server backend the **Python service is 40 MB** (a pure HTTP client) and the model lives in a
separate, restartable native process with native prompt-cache/slots.

## Honest read
- **No throughput win from the backend** — it's the same llama.cpp engine (12.8 vs the ~8 t/s
  in-proc reference is server defaults like flash-attn, not the language). Confirms the physics:
  Go/native serving does not make the model faster.
- **Total RAM is ~unchanged** (the model dominates either way) — the benefit is **isolation**:
  a lean, independently-restartable Python RAG process; model lifecycle/prompt-cache/concurrency
  handled by the native server; and on the swap-0 box, the Python side no longer competes with the
  model for its own multi-GB allocation.
- **When to use which:** `inproc` = simplest single-process dev. `llama-server` = production on the
  VM (native prompt-cache/slots, lean Python, restartable model). `ollama` = if the client prefers
  Ollama's model management (already installed on their box) — same engine.
- **A full Go rewrite of the RAG core is NOT warranted:** we'd lose the tested Python `ramcrusher`
  core + the Python ML stack (fastembed, flashrank, snowballstemmer) for no generation speedup.
  This prototype captures the real Go/native benefit (isolation) with a ~60-line adapter instead.

## Rollout
Set `RAG_LLM_BACKEND=llama-server RAG_LLM_URL=http://llm:8080` and run `llama-server` (or Ollama)
as a second compose service on the `atlanty` network; the Python sidecar stays a lean RAG front.
Re-measure on the VM.
