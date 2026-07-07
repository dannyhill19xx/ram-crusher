# Atlanty RAG sidecar

Self-hosted **Russian streaming RAG** for `mp-core-api` (business club «Атланты»). FastAPI +
llama.cpp (Qwen2.5 Q4), reusing RAM Crusher's retrieval + `MemoryBudget`. Replaces the external
Anthropic chat: data stays in the club's perimeter, no per-token cost, answers with citation links.

## Endpoints
- `POST /chat` — **SSE stream**. Body `{question, domain?:[], fresh?:bool, max_tokens?:int}`.
  Events: `token {delta}` … then `done {links:[{kind,ref_id,title,score}]}`; `error {message}` on failure.
- `GET /health` — `{status, model, chunks}`.
- `POST /reindex` — rebuild the index from Postgres.

## Config (env, see `service/config.py`)
`RAG_MODEL=qwen2.5-3b|qwen2.5-7b` · `RAG_MODEL_PATH=…gguf` · `RAG_PG_DSN=postgres://…` ·
`RAG_RAM_BUDGET_GB=8` (match the container mem_limit) · `RAG_CONTEXT_TOKENS=256` (small ⇒ fast TTFT) ·
`RAG_N_CTX=1024` · `RAG_MAX_TOKENS=384` · `RAG_THREADS=4`.

## Run (local)
```
RAG_PG_DSN=postgres://user:pw@host/db RAG_MODEL_PATH=models/qwen2.5-3b-instruct-q4_k_m.gguf \
  RAG_MODEL=qwen2.5-3b python -m uvicorn service.entry:app --port 8000
```
Docker: `docker build -f service/Dockerfile.rag -t atlanty-rag .` (build from repo root).

## Measured (Phase 0, dev box; re-measure on the VM)
| model | prefill t/s | decode t/s | TTFT@1024ctx | TTFT@256ctx |
|---|---|---|---|---|
| 7B Q4 | 18.1 | 6.6 | ~57 s | ~14 s |
| 3B Q4 | 40.4 | 8.3 | ~25 s | ~6 s |

Streaming hides **decode**, not **prefill** ⇒ keep the RAG context small; **3B is the interactive
pick**, 7B for batch/quality. Russian retrieval eval (`spike/atlanty_rag_eval.py`): recall@3 = 1.00.

## Honest scope
Uses RAM Crusher's retrieval + `MemoryBudget` — **not** the KV-sparsity/offload/swarm research
(irrelevant for small-context RAG here). Does **not** raise the model ceiling (7B/CPU); that needs
GPU/RAM. v1 indexes **public** club content only (Department/Event/Post/Comment); private chats and
mask-gated profile fields are **not** indexed (privacy, spec §6). Plan 2 = .NET `IAtlantGptClient` +
`/chat/stream` + fallback; Plan 3 = deploy the `rag` service on the VM.
