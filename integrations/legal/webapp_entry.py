"""Production ASGI for the legal appliance. Served by uvicorn (see deploy/legal/). Everything is
local: model weights, index, SQLite store, uploaded/intake documents. Env:
  LEGAL_MODEL / LEGAL_MODEL_PATH   model key + GGUF path (default shippable Apache-2.0 7B)
  LEGAL_N_CTX (4096) / RAG_THREADS (4)
  LEGAL_DB (/data/legal.db) / LEGAL_UPLOAD_DIR (/data/uploads)
  LEGAL_INTAKE_DIR                 optional watched folder / mounted share scanned at startup
  RAG_HYBRID (1)                   use dense+BM25 hybrid search if the embedder is available
"""
import os

from service.config import RagConfig
from service.llm import make_stream_fn
from service.rag import build_index
from integrations.legal.auth import parse_users
from integrations.legal.store import LegalStore
from integrations.legal.webapp import create_legal_app, scan_folder


def _try(factory, label):
    try:
        return factory()
    except Exception as ex:                      # missing optional dep -> degrade, don't crash
        print(f"[legal] {label} unavailable, continuing without it: {ex}", flush=True)
        return None


_cfg = RagConfig(model_key=os.getenv("LEGAL_MODEL", "qwen2.5-7b"),
                 model_path=os.getenv("LEGAL_MODEL_PATH", "/models/qwen2.5-7b-instruct-q4_k_m.gguf"),
                 n_ctx=int(os.getenv("LEGAL_N_CTX", "4096")), max_tokens=700,
                 threads=int(os.getenv("RAG_THREADS", "4")), chat_format="chatml")

# hybrid search embedder (optional; BM25-only if unavailable)
_embed = _try(lambda: __import__("service.embed", fromlist=["make_embedder"]).make_embedder(_cfg.embed_model),
              "embedder") if _cfg.hybrid else None
_embed_fns = _embed if _embed else None

_stream = make_stream_fn(cfg=_cfg)
_store = LegalStore(os.getenv("LEGAL_DB", "/data/legal.db"))
_index = build_index([], embed_fns=_embed_fns, dense_weight=_cfg.dense_weight)

app = create_legal_app(_stream, store=_store, index=_index,
                       upload_dir=os.getenv("LEGAL_UPLOAD_DIR", "/data/uploads"),
                       embed_fns=_embed_fns,
                       # LEGAL_USERS='alice:pw:lawyer,bob:pw:viewer' (roles) OR LEGAL_PASSWORD (single);
                       # unset = open (demo).
                       users=parse_users(os.getenv("LEGAL_USERS")) or None,
                       password=os.getenv("LEGAL_PASSWORD"),
                       secret=os.getenv("LEGAL_SECRET"))

# warm the model so the first real request isn't cold
for _ in _stream("Разогрев модели.", "", "Разогрев.", 4):
    pass

# optional watched-folder / SMB-share intake at startup
_intake = os.getenv("LEGAL_INTAKE_DIR", "")
if _intake:
    n = scan_folder(app, _intake)
    print(f"[legal] intake scan of {_intake}: {n} new document(s) analyzed", flush=True)
