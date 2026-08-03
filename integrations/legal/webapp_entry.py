"""Production ASGI for the legal appliance. Served by uvicorn (see deploy/legal/). Everything is
local: model weights, index, SQLite store, uploaded/intake documents. Env:
  LEGAL_MODEL / LEGAL_MODEL_PATH   model key + GGUF path (default shippable Apache-2.0 7B)
  LEGAL_N_CTX (4096) / RAG_THREADS (4)
  LEGAL_DB (/data/legal.db) / LEGAL_UPLOAD_DIR (/data/uploads)
  LEGAL_INTAKE_DIR                 archive folder / mounted share: seeded at startup AND the only
                                   path POST /legal/seed is allowed to read (it comes from a form)
  RAG_HYBRID (1)                   use dense+BM25 hybrid search if the embedder is available
  RAG_DENSE_ABSTAIN_FLOOR          override the appliance's "nothing matched" floor (0 = never)
  LEGAL_USERS / LEGAL_PASSWORD     REQUIRED: who may sign in (see require_access_control below)
  LEGAL_SECRET                     cookie-signing key; unset = random per process (sessions drop
                                   on restart), never a constant
  LEGAL_ALLOW_ANONYMOUS            deliberate opt-out: serve with NO login (single-user pilot)
"""
import os

from service.config import RagConfig
from service.llm import make_stream_fn, make_token_counter
from integrations.legal.auth import parse_users, require_access_control
from integrations.legal.store import LegalStore
from integrations.legal.webapp import create_legal_app, resolve_abstain_floor, scan_folder

# Access control is decided FIRST, before the 4.7 GB model is touched: an operator who forgot to
# configure a login should learn that in a second, not after a five-minute boot. Everything shipped
# in deploy/legal/ used to default LEGAL_USERS/LEGAL_PASSWORD/LEGAL_SECRET to empty, and empty users
# means auth is off -- so following the README published the holding's entire contract archive on
# 0.0.0.0:8000 with no login. This raises instead, naming exactly what to set; LEGAL_ALLOW_ANONYMOUS
# is the deliberate, logged escape hatch for a genuine single-user air-gapped pilot.
_users = parse_users(os.getenv("LEGAL_USERS")) or None
_password = os.getenv("LEGAL_PASSWORD") or None
require_access_control(_users, _password)


def _try(factory, label):
    try:
        return factory()
    except Exception as ex:                      # missing optional dep -> degrade, don't crash
        print(f"[legal] {label} unavailable, continuing without it: {ex}", flush=True)
        return None


_cfg = RagConfig(model_key=os.getenv("LEGAL_MODEL", "qwen2.5-7b"),
                 model_path=os.getenv("LEGAL_MODEL_PATH", "/models/qwen2.5-7b-instruct-q4_k_m.gguf"),
                 n_ctx=int(os.getenv("LEGAL_N_CTX", "4096")), max_tokens=700,
                 threads=int(os.getenv("RAG_THREADS", "4")),
                 # Was hardcoded to "chatml", which silently overrode RAG_CHAT_FORMAT and made
                 # every model with its own template unusable here. GigaChat3.1 is one: it needs
                 # RAG_CHAT_FORMAT= (empty) so llama.cpp applies the template inside the GGUF.
                 # Empty string -> None in service/llm.py, which is exactly that.
                 chat_format=os.getenv("RAG_CHAT_FORMAT", "chatml"))

# hybrid search embedder (optional; BM25-only if unavailable)
_embed = _try(lambda: __import__("service.embed", fromlist=["make_embedder"]).make_embedder(_cfg.embed_model),
              "embedder") if _cfg.hybrid else None
_embed_fns = _embed if _embed else None

_stream = make_stream_fn(cfg=_cfg)
_store = LegalStore(os.getenv("LEGAL_DB", "/data/legal.db"))
_intake = os.getenv("LEGAL_INTAKE_DIR", "")

# The index is built by the factory, not here. This file used to build its own and pass it in --
# and left out `dense_abstain_floor`, which service/app.py passes in all three of its build_index
# calls. Under the shipped RAG_HYBRID=1 with the embedder present, RRF gives every chunk a positive
# score, so search_clauses' `score <= 0` drop never fired and the appliance answered every query,
# including nonsense -- with ТКП §7 measuring exactly that refusal rate as a pilot criterion. Two
# construction sites for one index is how the second one gets forgotten; now there is one.
app = create_legal_app(_stream, store=_store,
                       upload_dir=os.getenv("LEGAL_UPLOAD_DIR", "/data/uploads"),
                       embed_fns=_embed_fns,
                       dense_weight=_cfg.dense_weight,
                       dense_abstain_floor=resolve_abstain_floor(_cfg.dense_abstain_floor),
                       intake_root=_intake,
                       # LEGAL_USERS='alice:pw:lawyer,bob:pw:viewer' (roles) OR LEGAL_PASSWORD
                       # (single). Both empty only gets this far under LEGAL_ALLOW_ANONYMOUS.
                       users=_users,
                       password=_password,
                       secret=os.getenv("LEGAL_SECRET"),
                       # The model's OWN tokenizer, loaded vocab-only (~1 s, ~89 MB, no weights).
                       # Without it the analysis cannot tell a finished summary from one that ran
                       # out of budget, and the page shows a sentence ending mid-word as complete.
                       count_tokens=make_token_counter(_cfg))

# warm the model so the first real request isn't cold
for _ in _stream("Разогрев модели.", "", "Разогрев.", 4):
    pass

# Archive intake at startup: index for SEARCH only (recursive, incremental by (mtime,size)).
# No per-document model analysis -- that used to make boot take hours on a few hundred documents
# and now runs on demand from the document list. The same seed is reachable at POST /legal/seed,
# so an operator who drops new files into the share does not have to restart the appliance.
if _intake:
    n = scan_folder(app, _intake)
    print(f"[legal] intake seed of {_intake}: {n} document(s) indexed for search", flush=True)
