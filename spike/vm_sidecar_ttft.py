"""Measure the DEPLOYED sidecar's real end-to-end latency on the VM: POST /chat (SSE) and
time TTFT (time to first token event) + decode tok/s. Run ON the VM against the running
sidecar to get honest numbers on the real Zen4/4-vCPU hardware.

Run: python -m spike.vm_sidecar_ttft [base_url] [question]
"""
import json
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
QUESTION = sys.argv[2] if len(sys.argv) > 2 else "Когда ближайшее мероприятие и кто спикер?"


def main():
    body = {"question": QUESTION, "domain": [], "fresh": False, "max_tokens": 200}
    t0 = time.time()
    first = None
    tokens = 0
    links = []
    current = None
    with httpx.stream("POST", BASE.rstrip("/") + "/chat", json=body, timeout=600.0) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            line = (line or "").strip()
            if line.startswith("event:"):
                current = line[len("event:"):].strip()
                continue
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if current == "token":
                if first is None:
                    first = time.time()
                tokens += 1
            elif current == "done":
                try:
                    links = json.loads(payload).get("links", [])
                except Exception:
                    pass
            elif current == "error":
                print(f"sidecar error: {payload}"); return
    end = time.time()
    ttft = (first - t0) if first else float("nan")
    decode = (tokens - 1) / (end - first) if first and end > first else float("nan")
    print(f"  sidecar: {BASE}")
    print(f"  question: {QUESTION}")
    print(f"  TTFT (time to first token): {ttft:.2f} s")
    print(f"  decode: {decode:.1f} tok/s   (~{tokens} token events, total {end - t0:.1f} s)")
    print(f"  links: {links}")
    print("  (real hardware. If TTFT high -> lower RAG_CONTEXT_TOKENS or use a RU-dense-tokenizer model.)")


if __name__ == "__main__":
    main()
