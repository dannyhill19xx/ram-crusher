# Legal appliance — deployment & integration

Self-contained on-prem web application for a holding's in-house legal team: analyze contracts
(card, risks, missing protective clauses, broken cross-references), summarize long documents, and
search across all documents — **entirely on the customer's server, no data leaves the contour.**

## Architecture
```
browser ──▶ legal-appliance (FastAPI, integrations.legal.webapp_entry)
                 ├─ integrations/legal  (analyze · review · report)
                 ├─ service/            (RAG search index, page citations)
                 ├─ llama.cpp + GGUF    (local model, CPU; AVX-512)
                 └─ SQLite /data        (documents · analyses · audit)
   /models (ro)  ·  /data (rw)  ·  /intake (ro, optional share)
```

## One-command deploy (Linux + Docker)
```bash
cp deploy/legal/.env.example deploy/legal/.env      # set model file; optionally INTAKE_DIR
mkdir -p models data intake                         # put the GGUF in ./models

# REQUIRED — who may sign in. Without this the appliance refuses to start (see Security below).
echo 'LEGAL_USERS=ivanov:ЗАДАЙТЕ-ПАРОЛЬ:lawyer,petrova:ЗАДАЙТЕ-ПАРОЛЬ:viewer' >> deploy/legal/.env
echo "LEGAL_SECRET=$(openssl rand -hex 32)"                                   >> deploy/legal/.env

docker compose -f deploy/legal/compose.yaml --env-file deploy/legal/.env up -d --build
curl localhost:8000/health
```
Open `http://<server>:8000/` — sign in, then upload a contract, get the risk report, search
documents. `/health` is the only route that stays open without a session.

## Presentable demo (instant, no wait)
To *show* the app (before real creds/documents), launch the seeded demo — it boots instantly
(model loaded lazily only on a live upload) and opens with the real analysis of a sample contract
(risk report + working search):
```bash
python -m uvicorn integrations.legal.demo_entry:app --host 0.0.0.0 --port 8000
# open http://localhost:8000/  — a sample contract is already analyzed; try the search box
```
A live upload will lazily load the model (minutes on CPU); the seeded document is instant.

## Document intake (v1)
- **Upload** via the web UI (PDF / DOCX / TXT).
- **Watched folder / SMB share**: set `LEGAL_INTAKE_DIR=/intake` and mount the share to `INTAKE_DIR`;
  new files are analyzed at startup (already-seen files are skipped).
- **(Phase 2) Connector** to their DMS/DB — add an adapter under `integrations/legal/` that pushes
  documents in, mirroring `integrations/atlanty` (no core changes).

## Security / compliance
**Authentication is required, and it is not on by default — you configure it.** The appliance
listens on `0.0.0.0:8000` and serves a holding's confidential contract archive, so the deployment
refuses to start unless one of these is set in `deploy/legal/.env`:

| variable | meaning |
|---|---|
| `LEGAL_USERS` | `user:password:role,…` — `lawyer`/`admin` may upload, analyze and edit the draft; `viewer` may only search and read. This is the «разграничение прав доступа» in the commercial proposal. |
| `LEGAL_PASSWORD` | a single shared password instead (maps to one user `user`, role `lawyer`). |
| `LEGAL_ALLOW_ANONYMOUS=1` | **deliberate opt-out**: run with NO login. Only defensible for a single-user, air-gapped pilot; a banner is printed in the log on every boot. |

- `LEGAL_SECRET` signs the session cookies. **There is no default** — a constant default would let
  anyone holding a copy of the source mint an `admin` cookie for every appliance whose operator had
  not overridden it, which is exactly the defect this replaced. Leave it empty and each process
  generates a random key: safe, but everyone is signed out whenever the container restarts. Set it
  (`openssl rand -hex 32`) to keep sessions across restarts.
- Every mutating request (POST/PUT/PATCH/DELETE) is gated on the role, by HTTP method rather than by
  a list of paths, so a route added later cannot be forgotten. `GET /health` is the only
  unauthenticated route.
- Sessions expire after 12 h. There is no password rotation, lockout or directory/AD-SSO yet —
  credentials live in the `.env` on the customer's server. Treat that file as a secret and restrict
  the port to the legal team's network segment.
- No external/cloud calls; runs without Internet. `mem_limit` = hard swap=0 ceiling.
- SQLite + uploads persist under `/data` (back it up; it holds the documents + analyses). Deleting
  that directory deletes everything the appliance holds — the customer keeps full control of both.
- Audit log of login/upload/analyze/search/draft/export actions in the store (`audit` table).
  **Honest limit:** the table records `(ts, action, detail)` and has no user column — only the
  `login` rows name an account, so an action cannot currently be attributed to the lawyer who
  performed it. The proposal's «журналирование действий пользователей» is therefore delivered at
  the action level, not yet per user; adding the actor to `LegalStore.log` is the open item.
- Use an Apache-2.0 model for a paid deployment (`qwen2.5-7b`); `qwen2.5-3b` is non-commercial (dev only).

## Integration steps (delivery)
1. Discovery: formats/volume, where documents live, auth, server specs, security requirements.
2. Deploy the stack in the customer contour; load 5–10 real contracts (upload or share).
3. Configure tenant vocabulary (типы: договор/допсоглашение/протокол разногласий/претензия/локальный акт).
4. Pilot with agreed metrics (time-to-analyze, share of risks caught); then roll out to the archive.

## Honest limits
- CPU analysis of a large document takes minutes (map-reduce); spec a GPU box for interactive speed.
- Outputs are drafts / candidate findings **with source citations** — the lawyer decides (human-in-the-loop).
- v1 scope: intake + contract analysis + search. Drafting (`service/draft.py`) is wired but off the
  default UI until phase 2.
