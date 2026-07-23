"""Live end-to-end legal analysis on a REAL contract PDF with a REAL model (dev: qwen2.5-3b).
Writes spike/legal_demo/demo_out.json. Run: PYTHONIOENCODING=utf-8 python -m spike.legal_demo.run_demo"""
import json
import os
import time

from service.config import RagConfig
from service.documents import ingest_document
from service.llm import make_stream_fn
from service.review import review_document
from integrations.legal.pipeline import analyze_document

PATH = "spike/legal_demo/contract.pdf"
OUT = os.getenv("DEMO_OUT", "spike/legal_demo/demo_out.json")


def main():
    t0 = time.time()
    cfg = RagConfig(model_key=os.getenv("DEMO_MODEL", "qwen2.5-3b"),
                    model_path=os.getenv("DEMO_MODEL_PATH", "models/qwen2.5-3b-instruct-q4_k_m.gguf"),
                    n_ctx=4096, max_tokens=400, threads=4, chat_format="chatml")
    stream = make_stream_fn(cfg=cfg)
    res = analyze_document(PATH, stream)
    docs = ingest_document(PATH)
    full = "\n".join(d.get("text", "") for d in docs)
    rev = review_document(stream, full)
    out = {"source": res["source"], "pages": res["pages"], "card": res["card"],
           "risks": res["risks"], "summary": res["summary"], "review": rev,
           "secs": round(time.time() - t0, 1)}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("DONE in", out["secs"], "s")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
