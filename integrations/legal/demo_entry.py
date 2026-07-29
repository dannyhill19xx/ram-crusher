"""Presentable demo of the legal appliance.

Instant boot: the model is loaded LAZILY (only on the first live upload/analyze), and the app is
SEEDED with the real 7B analysis of the sample contract, so the UI opens immediately with a document,
its risk report, and working search — nothing to wait for at demo time. Live upload still runs the
real model. BM25 search (no embedder download) keeps boot instant.

Serve:  uvicorn integrations.legal.demo_entry:app --host 0.0.0.0 --port 8000
"""
import os

from service.config import RagConfig
from service.llm import make_stream_fn
from integrations.legal.demo import demo_preload
from integrations.legal.webapp import create_legal_app


def _lazy_stream():
    cfg = RagConfig(model_key=os.getenv("LEGAL_MODEL", "qwen2.5-7b"),
                    model_path=os.getenv("LEGAL_MODEL_PATH", "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
                    n_ctx=int(os.getenv("LEGAL_N_CTX", "4096")), max_tokens=700,
                    threads=int(os.getenv("RAG_THREADS", "4")), chat_format="chatml")
    holder = {}

    def stream(system, context, question, max_tokens):
        if "fn" not in holder:                      # defer model load to the first live analyze
            holder["fn"] = make_stream_fn(cfg=cfg)
        yield from holder["fn"](system, context, question, max_tokens)
    return stream


app = create_legal_app(_lazy_stream(),
                       upload_dir=os.getenv("LEGAL_UPLOAD_DIR", "spike/legal_demo/uploads"),
                       preload=demo_preload())
