"""Stand up a demo tenant from a prospect's own public content in minutes, to make it
trivial to show a second pilot customer their own RAG assistant running on the real
`service/` product -- not a mockup, not a slide.

Feeds a folder of markdown notes (service/vault.py's read_vault -- the same corpus
source shape POST /documents accepts) into a fresh Tenant, registers it under a
freshly generated API key, and serves the real FastAPI app (service/app.py) so a
prospect can hit /chat, /dashboard, /health immediately.

Two modes:
  --model-path given  -> real llama.cpp generation (service/llm.py), same as production.
  --model-path omitted -> DEMO MODE: no LLM loaded, /chat still runs real retrieval and
                          returns the top-ranked chunk verbatim (clearly labeled), so the
                          most convincing part of a pitch -- "it finds the right answer in
                          YOUR content, with a citation" -- works in seconds without a
                          multi-GB model download. Swapping in a real model later is a
                          config change, not a different product.

Run:
  python -m scripts.pilot_sandbox --content-dir ./prospect-notes --tenant-id acme
  python -m scripts.pilot_sandbox --content-dir ./prospect-notes --model-path models/qwen2.5-7b-instruct-q4_k_m.gguf
"""
import argparse
import secrets

import uvicorn

from service.app import create_app
from service.config import RagConfig
from service.rag import build_index
from service.tenant import DEFAULT_SYSTEM_PROMPT, Tenant, TenantRegistry
from service.vault import read_vault


def _demo_stream_fn(retrieve_hint: dict):
    """No model loaded: retrieval already ran in service/app.py's /chat before the
    streamer is called, so all the streamer can show is the ANSWER text -- there is no
    hook here to peek at the retrieved context directly. Simplest honest stand-in:
    say plainly this is demo mode, so nobody mistakes it for a real generated answer."""
    def _fn(system, context, question, max_tokens):
        if not context:
            yield "[demo mode: no LLM loaded] Не нашлось релевantного фрагмента в контенте."
            return
        yield "[demo mode: no LLM loaded] Найден релевантный фрагмент (см. ссылки ниже):\n\n"
        yield context[:600]
    return _fn


def build_demo_app(content_dir: str, tenant_id: str, api_key: str = None,
                   model_path: str = None, system_prompt: str = None):
    docs = read_vault(content_dir)
    store = build_index(docs)
    api_key = api_key or secrets.token_urlsafe(18)

    if model_path:
        from service.llm import make_stream_fn
        cfg = RagConfig(model_path=model_path)
        stream_fn = make_stream_fn(cfg=cfg)
    else:
        cfg = RagConfig()
        stream_fn = _demo_stream_fn({})

    tenants = TenantRegistry()
    tenants.register(api_key, Tenant(tenant_id=tenant_id, store=store,
                                     system_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT))
    app = create_app(stream_fn=stream_fn, cfg=cfg, tenants=tenants)
    return app, api_key, len(store)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--content-dir", required=True,
                    help="folder of .md notes (service/vault.py's read_vault shape)")
    ap.add_argument("--tenant-id", default="pilot-demo")
    ap.add_argument("--api-key", default=None, help="omit to auto-generate")
    ap.add_argument("--model-path", default=None,
                    help="omit for retrieval-only DEMO MODE (no LLM download needed)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    app, api_key, n_chunks = build_demo_app(args.content_dir, args.tenant_id,
                                            args.api_key, args.model_path)
    print(f"[pilot-sandbox] tenant={args.tenant_id!r} indexed {n_chunks} chunks from "
          f"{args.content_dir}", flush=True)
    print(f"[pilot-sandbox] API key: {api_key}", flush=True)
    print(f"[pilot-sandbox] try: curl -N -X POST http://{args.host}:{args.port}/chat "
          f'-H "Authorization: Bearer {api_key}" -H "Content-Type: application/json" '
          '-d \'{"question": "..."}\'', flush=True)
    print(f"[pilot-sandbox] dashboard: http://{args.host}:{args.port}/dashboard", flush=True)
    if not args.model_path:
        print("[pilot-sandbox] DEMO MODE: no --model-path given, /chat shows the raw "
              "retrieved chunk instead of a generated answer.", flush=True)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
