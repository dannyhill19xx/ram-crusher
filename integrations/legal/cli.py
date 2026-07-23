"""On-prem legal document analysis — CLI.

    python -m integrations.legal.cli <path> [--model KEY] [--model-path P]
        [--json out.json] [--report out.html] [--n-ctx N]

Runs ingestion + analyze_document (card, risks, summary) + document review on a real model, entirely
locally. Writes JSON and/or a self-contained HTML report. Default model is the shippable Apache-2.0
7B (qwen2.5-3b is non-commercial — do not use for a paid deployment).
"""
import argparse
import json
import time

from service.config import RagConfig
from service.documents import ingest_document
from service.llm import make_stream_fn
from service.review import review_document
from integrations.legal.pipeline import analyze_document
from integrations.legal.report import render_report


def analyze(path: str, *, model_key: str, model_path: str, n_ctx: int = 4096,
            max_tokens: int = 700, threads: int = 4) -> dict:
    cfg = RagConfig(model_key=model_key, model_path=model_path, n_ctx=n_ctx,
                    max_tokens=max_tokens, threads=threads, chat_format="chatml")
    stream = make_stream_fn(cfg=cfg)
    res = analyze_document(path, stream)
    full = "\n".join(d.get("text", "") for d in ingest_document(path))
    res["review"] = review_document(stream, full)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="integrations.legal.cli", description="On-prem legal document analysis")
    ap.add_argument("path", help="document to analyze (PDF/DOCX/TXT)")
    ap.add_argument("--model", default="qwen2.5-7b")
    ap.add_argument("--model-path", default="models/Qwen2.5-7B-Instruct-Q4_K_M.gguf")
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--json", dest="json_out", default=None, help="write result JSON here")
    ap.add_argument("--report", dest="report_out", default=None, help="write HTML report here")
    a = ap.parse_args(argv)

    t0 = time.time()
    res = analyze(a.path, model_key=a.model, model_path=a.model_path, n_ctx=a.n_ctx)
    res["secs"] = round(time.time() - t0, 1)
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
    if a.report_out:
        with open(a.report_out, "w", encoding="utf-8") as fh:
            fh.write(render_report(res))
    n_flags = len((res.get("risks") or {}).get("flags") or [])
    n_missing = len((res.get("risks") or {}).get("missing_protections") or [])
    print(f"analyzed {res.get('source')} ({res.get('pages')} pp) in {res['secs']}s: "
          f"{n_flags} risks, {n_missing} missing clauses"
          + (f" -> {a.report_out}" if a.report_out else ""))


if __name__ == "__main__":
    main()
