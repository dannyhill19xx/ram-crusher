# Atlanty RAG sidecar

Self-hosted **Russian streaming RAG** for `mp-core-api` (business club «Атланты»). FastAPI +
llama.cpp (Qwen2.5 Q4), reusing RAM Crusher's retrieval + `MemoryBudget`. Replaces the external
Anthropic chat: data stays in the club's perimeter, no per-token cost, answers with citation links.

## Endpoints
- `POST /chat` — **SSE stream**. Body `{question, domain?:[], fresh?:bool, max_tokens?:int}`.
  Events: `token {delta}` … then `done {links:[{kind,ref_id,title,score}]}`; `error {message}` on failure.
- `GET /health` — `{status, model, chunks}`.
- `POST /reindex` — rebuild the index from Postgres.

## Implemented speedups ("NOW" block, see `docs/optimization/2026-07-08-atlanty-speedup-plan.md`)
- **Native AVX-512 build** — `Dockerfile.rag` forces a from-source `llama-cpp-python` compile with
  Zen4 AVX-512/VNNI/BF16 and asserts `AVX512=1` (pip wheels are AVX2-only — up to ~10× prefill lost).
- **Hybrid retrieval** (`rag.py` + `embed.py`, BM25 + dense fastembed, RRF k=60, `RAG_HYBRID=1`) —
  dense recovers paraphrase/synonym hits BM25 misses (measured RU recall@3 0.75→1.00); shared
  embedder with the cache; degrades to BM25-only if fastembed is absent.
- **Cross-encoder rerank → top-k** (`rerank.py`, FlashRank multilingual) — retrieve wide, keep few chunks ⇒ small prompt.
- **Hard small context budget** (`RAG_CONTEXT_TOKENS`) + Russian-stemmed BM25 ⇒ short, high-recall prompt.
- **Semantic answer cache** (`cache.py`, fastembed) — repeats bypass retrieval+prefill+decode.
- **Single-flight + warm model** (`app.py`/`entry.py`) — one generation at a time on 4 vCPU; no cold start.
- **Strict RU "only-from-context, concise" prompt + tight stops** — contains small-model rambling/code-switch.
- **imatrix-calibrated Q4_K_M** on Russian text — free quality (see `docs/optimization/imatrix-recipe.md`).
- **Prompt-lookup decoding** — wired but **default OFF** (`RAG_PROMPT_LOOKUP=0`): lossless, but measured
  slower on this CPU in one test; enable + measure on the VM if the answer echoes context enough.

## Generation backend (swappable, `RAG_LLM_BACKEND`)
- `inproc` (default) — `llama-cpp-python` in-process.
- `llama-server` — HTTP to a native llama.cpp server (`RAG_LLM_URL`); model isolated in a separate
  C++ process, native prompt-cache/slots; Python stays lean (measured **40 MB** client vs **3.4 GB**
  server for 3B-Q4). Same engine ⇒ same tok/s (see `docs/optimization/2026-07-10-server-backend-prototype.md`).
- `ollama` — HTTP to Ollama (Go) `/api/generate` (`RAG_OLLAMA_MODEL`). Same ggml engine.

## Config (env, see `service/config.py`)
`RAG_MODEL=qwen2.5-3b|qwen2.5-7b` · `RAG_MODEL_PATH=…gguf` · `RAG_PG_DSN=postgres://…` ·
`RAG_RAM_BUDGET_GB=8` (match the container mem_limit) · `RAG_CONTEXT_TOKENS=256` (small ⇒ fast TTFT) ·
`RAG_N_CTX=1024` · `RAG_MAX_TOKENS=384` · `RAG_THREADS=4` · `RAG_THREADS_BATCH=4` ·
`RAG_RETRIEVE_K=20` · `RAG_RERANK_TOP=4` · `RAG_CACHE_THRESHOLD=0.95` · `RAG_PROMPT_LOOKUP=0`.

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
