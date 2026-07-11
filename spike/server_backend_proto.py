"""Prototype: generation via a NATIVE llama.cpp server (llama-server, C++) behind our RAG,
using the service HTTP backend (service/llm._llama_server_stream_fn) — same engine as
in-process, model isolated in a separate process. Measures: does streaming work end-to-end,
TTFT + decode tok/s (should ~match in-process), and the RAM SPLIT (lean Python client vs the
server process holding the model).

Run: PYTHONIOENCODING=utf-8 python -m spike.server_backend_proto [server_exe] [model_gguf]
"""
import os
import subprocess
import sys
import time

import httpx
import psutil

from service.config import RagConfig
from service.llm import make_stream_fn

SERVER = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/kandr/lc/build/bin/llama-server.exe"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "models/qwen2.5-3b-instruct-q4_k_m.gguf"
PORT = 8081
PROMPT = ("Ты — ассистент клуба «Атланты». Контекст: митап по нетворкингу в четверг в 19:00, "
          "спикер Анна Иванова.\nВопрос: когда митап и кто спикер? Ответь кратко.\nОтвет:")


def main():
    print(f"Starting llama-server ({os.path.basename(SERVER)}) with {MODEL} on :{PORT} ...")
    proc = subprocess.Popen(
        [SERVER, "-m", MODEL, "-c", "2048", "-t", "4", "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        # wait for readiness (/health -> 200 when the model is loaded)
        base = f"http://127.0.0.1:{PORT}"
        for _ in range(240):
            try:
                if httpx.get(base + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            print("server did not become ready"); return

        cfg = RagConfig()
        cfg.llm_backend = "llama-server"
        cfg.llm_url = base
        stream_fn = make_stream_fn(cfg=cfg)   # HTTP backend — does NOT import/load llama_cpp here

        # stream + time
        t0 = time.time(); first = None; parts = []
        for delta in stream_fn("Ты — ассистент клуба «Атланты».", "", PROMPT, 96):
            if first is None:
                first = time.time()
            parts.append(delta)
        t_end = time.time()
        answer = "".join(parts).strip()
        ttft = (first - t0) if first else float("nan")
        dec = (len(parts) - 1) / (t_end - first) if first and t_end > first else float("nan")

        # RAM split
        py_rss = psutil.Process().memory_info().rss / 1e6            # our (lean) client process
        srv_rss = psutil.Process(proc.pid).memory_info().rss / 1e6   # native server holds the model

        print("\n=== llama-server backend (native C++, model in separate process) ===")
        print(f"  answer: {answer[:160]}")
        print(f"  TTFT: {ttft:.1f}s   decode: {dec:.1f} tok/s   (~{len(parts)} chunks)")
        print(f"  RAM:  python client = {py_rss:.0f} MB   |   llama-server (model) = {srv_rss:.0f} MB")
        print("\n  Read: token throughput is the SAME engine (llama.cpp) as in-process — the win is")
        print("  the RAM/lifecycle SPLIT: the Python side stays lean (no model loaded), the model")
        print("  lives in a managed native process with prompt-cache/slots. In-process 3B reference")
        print("  (earlier bench): prefill ~40 t/s, decode ~8.3 t/s, model loaded INTO python (~2+ GB).")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
