# Atlanty RAG Sidecar — Design Spec

> **Superseded (2026-07-22):** the direct-Postgres-coupled architecture described
> below moved out of `service/` (the core product) into `integrations/atlanty/`
> during the multi-tenancy refactor, so customers integrate by pushing documents
> into a generic API rather than us reaching into their DB. This doc is kept as a
> historical record of the original design; see `service/tenant.py` and
> `integrations/atlanty/` for the current architecture.

**Date:** 2026-07-07
**Client:** Atlanty (business club "Атланты"), consumer `mp-core-api` (.NET 9, clean architecture).
**Author:** RAM Crusher team.
**Status:** Approved (design), ready for implementation planning.

---

## 1. Goal (one sentence)

Replace `mp-core-api`'s external Anthropic Claude chat with a **self-hosted, Russian, streaming RAG assistant** that runs on the club's existing CPU-only VM, answers with **source citations (`links`)**, and never OOM-kills the box — built on RAM Crusher's retrieval + memory-budget core.

## 2. Drivers (what the client asked for, verified)

1. **Drop the external Anthropic dependency** — data stays in the club's own perimeter, no per-token cost, predictable fixed hardware cost.
2. **Better assistant** — semantic RAG with citation links, replacing today's keyword-lookup with no links.
3. **Cheaper / predictable** — no external token billing.

**Explicitly NOT a driver (honest):** "a more powerful model (14B–32B)". That is impossible on this hardware with or without RAM Crusher (weights-bound + no GPU); the real lever is a GPU instance or more RAM. We do not claim otherwise.

## 3. Hardware envelope (the binding constraints)

Single Yandex Cloud VM (`deploy/production/docker-compose.yml`, bridge network `atlanty`):
- **RAM 15 GiB total**, ~8–10 GiB realistically free (shared with staging+prod .NET API, postgres×2, minio×2, livekit, coturn). **swap = 0 → RAM overrun is an OOM-kill, not a slowdown.**
- **CPU 4 vCPU** (AMD EPYC Genoa / Zen4 → **AVX-512** available, good for llama.cpp), only 4 threads, shared with all services.
- **No GPU.** Inference is CPU-only.
- **Disk 173 GB free** (models + index fit easily).

Consequences baked into the design: a Q4 7B (~4.5 GB) or 3B (~2 GB) fits **only with an explicit `mem_limit`**; interactive latency is **prefill-bound** on 4 cores (streaming hides decode, not prefill); the KV cache is tiny (RAG keeps context small) so RAM Crusher's KV-sparsity/offload/swarm research is **not used here** — only its retrieval + memory-budget layer.

## 4. Current state of `mp-core-api` (verified facts)

- **Chat:** `POST /api/v1/gpt/chat` `{message, context?}` → `{reply (markdown), timestamp}`, `[Authorize]`, rate-limit `gpt-strict` (10/min per user), `MaxMessageLength=4000`, `MaxContextLength=500`. Always `200`; only `400`s are length-cap + empty-message (legacy `{error:"..."}` envelope).
- **Backend:** `ChatCommandHandler.CallClaude` posts to `api.anthropic.com/v1/messages`, `model=claude-haiku-4-5-20251001`, `max_tokens=1024`, Russian system prompt "Atlanty GPT — цифровой комьюнити-менеджер". **No `IAtlantGptClient`/`IGptClient` abstraction exists** (inline call). Empty `Anthropic:ApiKey` or any exception → **rule-based fallback** (still `200`).
- **"RAG-lite":** keyword-gated DB lookups only (`SearchActiveByNameForGptAsync` top-10 resident names; `GetUpcomingForGptAsync` top-5 events). No vector store, no embeddings, **no links/ids surfaced**.
- **Digest:** `GET /api/v1/digest/weekly` — pure DB aggregation, **no LLM**. Out of scope for v1 (chat is the chosen surface).
- **Postgres FTS already exists** for messages: `messages.body_tsv` tsvector with **russian + english stemmers** + GIN index + trigger — a ready Russian lexical substrate.

## 5. Data model for RAG (verified)

All entities are Postgres `DbSet`s via `MobileDbContext`, inherit `BaseEntity` (`Id: Guid`, `CreatedAt`, `UpdatedAt` UTC).

| Entity | File | Text fields (chunk source) | Link ref | Domain filter |
|---|---|---|---|---|
| **Department** (=Community/КВК) | `Domain/Entities/Department.cs` | `Name`, `Description`, `Constitution` (md ≤5000), `Subtitle` | `Id` | `Department.Id`; `ConversationId` = its group chat |
| **Event** | `Domain/Entities/Event.cs` | `Title`, `Description`, `ShortDescription`, `TargetAudience`, `SpeakerName` | `Id` (gate: `Status=Published`) | `CommunityId`→Department |
| **Post** | `Domain/Entities/Post.cs` | `Text`, `Title`, `Markdown`, `SearchText` | `Id` (gate: `DeletedAt==null`, `PublishedAt`) | `CommunityId`→Department |
| **Comment** | `Domain/Entities/Comment.cs` | `Body` | `Id`, `PostId` | via parent `Post.CommunityId` |
| **CommunityCategory** | `Domain/Entities/CommunityCategory.cs` | `Name` | — | `Slug` (only human-readable slug) → fans out to Departments |
| *Message (private)* | `Domain/Entities/Message.cs` | `Body` | `Id`, `ConversationId` | **DEFERRED (ACL, phase 2)** |
| *UserProfile (sensitive)* | `Domain/Entities/UserProfile.cs` | rich, mask-gated | `Id` | **DEFERRED (VisibleFields mask, phase 2)** |

**`domain[]` maps to:** a list of `Department.Id` (community/КВК) and/or `Conversation.Id` (chat), with `CommunityCategory.Slug` as a coarse alias that expands to member departments. Empty `domain[]` = club-wide.

**`fresh=true`:** bias retrieval toward recency — upcoming/published `Event`s and recent `Post`s (recency boost in ranking).

## 6. Privacy scope (v1 = public content only — non-negotiable)

v1 index ingests **only club-wide public content**: `Department` (incl. `Constitution`), **published** `Event`s, **public non-deleted** `Post`/`Comment`. It does **NOT** ingest:
- private `Message.Body` (guarded by `ConversationParticipant` ACL) — a flat index would leak DMs;
- mask-gated `UserProfile` fields (income/financials/family are owner-only via `VisibleFields`);
- `User` secrets (`Password`, `Login`, `Email`, phone).

Private-chat and profile RAG (with per-user ACL enforced at query time) is **phase 2**, explicitly deferred.

## 7. Architecture

```
Mobile ─TLS─ nginx ── MpCore.Api (.NET)
   POST /api/v1/gpt/chat/stream   (NEW, Server-Sent Events)
   POST /api/v1/gpt/chat          (KEPT, back-compat: buffers the stream → {reply, links, timestamp})
        │  IAtlantGptClient (NEW abstraction; today's inline Claude call is refactored behind it)
        │  HTTP + SSE (docker bridge 'atlanty')
   rag sidecar  (Python / FastAPI, reuses RAM Crusher core):
        1. retrieve(question, domain[], fresh)  → HybridRetriever (Cyrillic-fixed BM25 + optional dense)
        2. KnapsackPolicy → pack top chunks under a SMALL token budget (→ fast TTFT)
        3. WorkingWindow → prompt (cached system prefix + retrieved + question)
        4. llama.cpp (Qwen2.5-7B/3B Q4, AVX-512) → STREAM tokens over SSE
        5. final event → links[] (from retrieved chunk source metadata)
   ETL job:  Postgres (public content) → ContextStore chunks (+ source meta), refreshed on a schedule
```

**Failure path:** sidecar down / timeout / unhealthy → `IAtlantGptClient` throws → .NET falls back to the **existing rule-based** branch (chat still returns `200`; stream emits an `error` event then the rule-based reply).

## 8. Wire contracts

**Sidecar `POST /chat` (SSE)** — request:
```json
{ "question": "string (required)", "domain": ["<departmentId|conversationId|categorySlug>"],
  "fresh": false, "max_tokens": 384 }
```
SSE event stream:
```
event: token   data: {"delta":"..."}          (0..N, streamed as generated)
event: done    data: {"links":[{"kind":"event|post|community|comment","refId":"<guid>",
                                 "title":"...","score":0.83}], "usage":{"prefill_ms":..,"decode_tok_s":..}}
event: error   data: {"message":"..."}          (on failure; caller falls back)
```

**.NET `IAtlantGptClient`** (Application/Common/Interfaces):
```csharp
public interface IAtlantGptClient
{
    IAsyncEnumerable<GptStreamChunk> StreamAsync(
        string question, IReadOnlyList<string> domain, bool fresh,
        string? screenContext, CancellationToken ct);   // throws on transport failure
}
public sealed record GptStreamChunk(string? Delta, IReadOnlyList<GptLink>? Links, bool Done);
public sealed record GptLink(string Kind, Guid RefId, string Title, double Score);
```

**`links` scheme (default):** club entity references (`kind` + `refId`, mirroring `DigestHighlightDto.RefId`), **not** external URLs — the mobile client resolves `kind`+`refId` to its own deep-link/route. (If the client prefers absolute deep-link strings, that is a one-line formatting change; refId is the safe default.)

**`/chat/stream` response (SSE, .NET → mobile):** passthrough of `token`/`done`/`error`. Existing `POST /chat` stays for old clients: it buffers to `{reply, links, timestamp}` — `links` is **additive** (old clients ignore unknown fields → non-breaking). Length caps (4000/500) and `gpt-strict` rate-limit are preserved on both.

## 9. Latency & OOM plan

- **Phase 0 — measure, don't guess.** Bench prefill + decode tok/s for **Qwen2.5-7B-Instruct Q4** and **Qwen2.5-3B-Instruct Q4** at several context sizes; compute TTFT = prefill(context)/prefill_rate + first-token. Pick the interactive model by measured TTFT. (Measured on the dev box as a proxy; re-measured on the VM's Zen4/AVX-512/4-vCPU before go-live — a documented step.)
- **TTFT mitigations (all in the design):** small RAG context via `KnapsackPolicy` (budget ~512–1024 tokens); **prompt-prefix cache** for the static system prompt (llama.cpp `--prompt-cache` / kept KV); `max_tokens` cap (~384) + "answer concisely" instruction to bound decode; concise-first prompt.
- **OOM safety (swap=0):** hard `mem_limit` on the sidecar container (≈ weights + KV + runtime headroom, e.g. 7–8 GiB for 7B, 4 GiB for 3B); RAM Crusher `MemoryBudget` as the in-process guard (refuse/trim before allocation, never trigger OOM). Sidecar `/health` reports model+index loaded; unhealthy → .NET fallback.

## 10. Components (files)

**Sidecar — in the RAM Crusher repo (`e:\RAM Crusher`):**
- `service/app.py` — FastAPI: `POST /chat` (SSE), `GET /health`, `POST /reindex`.
- `service/llm.py` — `llama-cpp-python` wrapper: streaming generation, system-prefix prompt cache, concise-answer system prompt, `max_tokens`/temperature config.
- `service/etl.py` — Postgres → `ContextStore` chunks for **public** content only, carrying `{kind, refId, title, domainId}` source metadata for `links` + `domain[]` filtering; incremental by `UpdatedAt`.
- `service/rag.py` — glue: `retrieve → KnapsackPolicy → WorkingWindow`, applies `domain[]`/`fresh`, returns (prompt, links).
- `service/config.py` — env config (DB DSN, model path, budgets, mem limit).
- **Fix `ramcrusher/retriever.py`** — tokenizer `[A-Za-z0-9]+` → `[\wЀ-ӿ]+` (Cyrillic) + Russian stopwords; reuse `store/engine/policy/window/budget` unchanged.
- `Dockerfile.rag` — Python + llama.cpp built with AVX-512; non-root; healthcheck.

**`mp-core-api` (.NET, `d:\development\atlanty-dev\repos\mp-core-api`):**
- `MpCore.Application/Common/Interfaces/IAtlantGptClient.cs` — the interface + DTOs above.
- `MpCore.Infrastructure/.../RagAtlantGptClient.cs` — HTTP-SSE client to the sidecar; reads `Rag:BaseUrl`; `HttpClient` via `IHttpClientFactory`; throws on failure.
- Refactor `ChatCommandHandler` to depend on `IAtlantGptClient`; keep rule-based fallback; owns `Timestamp` + `BadRequest` discriminator (unchanged).
- `GptController` — add `POST /api/v1/gpt/chat/stream` (SSE, `IActionResult`/`Results.Stream`); keep `POST /chat`; add `links` to `GptChatResponse` (additive).
- DI registration in `MpCore.Infrastructure/DependencyInjection.cs`.

**Deploy (`deploy/production/docker-compose.yml`):**
- `rag` service on `atlanty` network, `mem_limit`, model volume, `/health` healthcheck, no host port (internal only).
- `Rag__BaseUrl=http://rag:8000` injected into the `api` service (same mechanism as `ANTHROPIC_API_KEY`).

## 11. Error handling

- Sidecar unreachable/timeout/`error` event → .NET rule-based fallback (existing seam); chat never 5xx's for LLM failure.
- Index empty / stale → answer from whatever is indexed; `/reindex` + scheduled refresh keep it current; a query with no retrieved chunks → model answers from system prompt only (still grounded to persona), `links=[]`.
- OOM guard: `mem_limit` + `MemoryBudget`; model/index load failure → `/health` unhealthy → fallback.
- Prompt-injection (S-032 stance preserved): user text length-capped; retrieved RAG content is inserted as *data*, never as instructions; `screenContext` is a hint only, never an authorization signal.

## 12. Testing

- **Python:** Cyrillic tokenization + Russian BM25 recall; ETL public-only filter (asserts no private `Message`/mask-gated profile field is ever indexed); `KnapsackPolicy` packs under budget; SSE contract (`token`/`done`/`error`); `links` payload shape; `domain[]` filter; `fresh` recency boost.
- **.NET:** `IAtlantGptClient` contract; `RagAtlantGptClient` SSE parsing; **fallback-on-sidecar-down** returns rule-based; `/chat/stream` E2E; `/chat` back-compat (old shape + additive `links`); length caps + rate-limit still enforced.
- **Russian RAG eval:** a small in-house Russian needle/QA set over sample club content (the client correctly noted retrieval quality was previously measured in English — re-evaluate on Russian). Report recall@k + answer-grounding.
- **Latency bench:** `spike/atlanty_latency.py` — 7B vs 3B, TTFT + decode tok/s vs context size; table in the deliverable.

## 13. Honest scope (what this is / is NOT)

- **Uses** RAM Crusher's retrieval (`store/retriever/engine/policy/window`) + `MemoryBudget`. **Does NOT use** the KV-sparsity / NVMe-offload / eviction / swarm research — irrelevant for small-context RAG on this box (the client is correct on the physics).
- **Does NOT raise the model ceiling.** 7B/CPU quality is the ceiling; more power needs GPU/RAM.
- **Interactive TTFT on CPU is the main risk**; mitigated by small context + prefix cache + model choice, and **validated by measurement**, not assumed.
- **v1 indexes public content only.** Private-chat/profile RAG (with ACL) and Digest-narrative generation are deferred to phase 2.
- **Two deploy topologies exist** (VM docker-compose and managed K8s); v1 targets the VM (matches the client's brief). K8s packaging is a later port.

## 14. Rollout phases

- **Phase 0:** latency bench (7B vs 3B) → choose interactive model.
- **Phase 1:** sidecar — Cyrillic fix, public-content ETL, HybridRetriever + Knapsack + Window, llama.cpp streaming, `/chat`+`/health`+`/reindex`, `mem_limit`, Russian eval.
- **Phase 2 (.NET):** `IAtlantGptClient` + `RagAtlantGptClient` + `ChatCommandHandler` refactor + `/chat/stream` + `links`, fallback, DI.
- **Phase 3 (deploy):** `rag` compose service on the VM, wire `Rag__BaseUrl`, healthcheck, VM latency re-measure, cutover from Anthropic.
- **Later:** private-chat/profile RAG with ACL; K8s port; Digest-narrative.
