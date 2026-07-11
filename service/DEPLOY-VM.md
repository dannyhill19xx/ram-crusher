# Atlanty RAG sidecar — VM deploy runbook

Deploys the self-hosted Russian RAG sidecar next to `mp-core-api` on the single VM
(15 GiB / 4 vCPU AMD Zen4 **AVX-512** / **swap=0**). The .NET API is already wired
(`Rag__BaseUrl` → uses the sidecar; unset or down → falls back to Anthropic/rule-based).
Compose service `rag` is defined in `mp-core-api/deploy/production/docker-compose.yml`.

## 1. Build the sidecar image (on an AVX-512 host — the VM qualifies)
From the RAM Crusher repo root:
```
docker build -f service/Dockerfile.rag -t atlanty-rag:latest .
```
The Dockerfile **forces** a from-source `llama-cpp-python` build with Zen4 AVX-512/VNNI/BF16 and
**asserts `AVX512=1` at build** (the single biggest free prefill win — the pip wheel is AVX2-only).
Building on a non-AVX-512 box fails that assert *by design*; build on the VM (or another
Zen4/AVX-512 host / CI) and optionally `docker push`, then set `RAG_IMAGE`.

## 2. Place the model on the VM
```
mkdir -p /opt/atlanty/models
huggingface-cli download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf \
  --local-dir /opt/atlanty/models
```
3B = the interactive tier (measured fastest TTFT). For a quality/batch tier set `RAG_MODEL=qwen2.5-7b`
+ its GGUF + `RAG_MEM_LIMIT=8g`. For ~half the Russian tokens (variant B) use a Russian-dense-tokenizer
4B (e.g. RuadaptQwen3-4B) — validate quality on a Russian golden set first.

## 3. Bring up the sidecar
```
cd /opt/atlanty                 # the mp-core-api checkout
cp deploy/production/.env.example .env    # fill secrets; RAG_* are already defaulted
docker compose -f deploy/production/docker-compose.yml up -d rag
# model load ~1-3 min; then check health:
docker compose exec rag python -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8000/health').read())"
```

## 4. Point the API at it (already wired) + restart
```
docker compose -f deploy/production/docker-compose.yml up -d api   # picks up Rag__BaseUrl=http://rag:8000
```
Smoke test (JWT required): `POST /api/v1/gpt/chat {"message":"когда ближайшее мероприятие?"}` → reply
from the sidecar; `POST /api/v1/gpt/chat/stream {"question":"..."}` → SSE `token`/`done{links}`.

## 5. Populate the index (public content)
```
docker compose exec rag python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/reindex',data=b'')"
```
(Boot-time indexing also runs; it degrades to an empty index if Postgres is momentarily down.)

## 6. Measure TTFT on the VM (the honest re-measure)
```
python -m spike.vm_sidecar_ttft http://127.0.0.1:8000
```
Reports TTFT (time to first token) + decode tok/s on the real Zen4/4-vCPU box. Compare to the
dev-box proxy (3B TTFT@256 ≈ 6 s). If TTFT is too high: lower `RAG_CONTEXT_TOKENS`, or switch to a
Russian-dense-tokenizer model.

## OOM safety (swap=0)
`rag` has `mem_limit` (default 5g for 3B). Consider adding `mem_limit` to the other services too —
on a swap=0 box any transient overrun is an OOM-kill, not a slowdown.

## Rollback
`docker compose stop rag` (or unset `RAG_BASE_URL`) → the API falls back to Anthropic/rule-based. No
mobile-client change needed.
