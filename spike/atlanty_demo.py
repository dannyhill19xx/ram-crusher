"""End-to-end proof of the Atlanty RAG sidecar with the REAL Qwen model: build an index
from sample public club content, run the actual FastAPI /chat (SSE) through llama.cpp,
and print the streamed grounded Russian answer + citation links.

Run: PYTHONIOENCODING=utf-8 python -m spike.atlanty_demo
Uses the 3B interactive pick + a small RAG context (fast TTFT)."""
import json
import time

from fastapi.testclient import TestClient

from service.app import create_app
from service.config import RagConfig
from service.llm import make_stream_fn
from service.rag import build_index

DOCS = [
    {"text": "КВК Маркетинг: сообщество резидентов о маркетинге. Ценности — помогать друг "
             "другу расти, делиться клиентами, честная обратная связь. Встречи по вторникам.",
     "kind": "community", "ref_id": "D1", "domain_id": "D1", "title": "КВК Маркетинг"},
    {"text": "Митап по нетворкингу для резидентов клуба пройдёт в четверг в 19:00 в Москве, "
             "спикер — Анна Иванова, тема: как заводить полезные связи.",
     "kind": "event", "ref_id": "E1", "domain_id": "D1", "title": "Митап по нетворкингу"},
    {"text": "Эксперт по венчурным инвестициям Пётр Смирнов помогает резидентам готовить "
             "раунды, оценку компании и общение с фондами.",
     "kind": "post", "ref_id": "P9", "domain_id": "D2", "title": "Помощь с инвестициями"},
]
QUESTION = "Когда митап по нетворкингу и кто спикер?"


def _parse_sse(text):
    events, ev = [], {}
    for line in text.splitlines():
        if line.startswith("event:"):
            ev["event"] = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            ev["data"] = json.loads(line.split(":", 1)[1].strip())
        elif line == "" and ev:
            events.append(ev); ev = {}
    if ev:
        events.append(ev)
    return events


def main():
    cfg = RagConfig(model_key="qwen2.5-3b",
                    model_path="models/qwen2.5-3b-instruct-q4_k_m.gguf",
                    rag_context_tokens=256, n_ctx=1024, max_tokens=120)
    print(f"Loading {cfg.model_path} (3B Q4) + indexing {len(DOCS)} public docs ...")
    store = build_index(DOCS)
    app = create_app(store=store, stream_fn=make_stream_fn(cfg=cfg), cfg=cfg)
    client = TestClient(app)

    print(f"\nQ: {QUESTION}\nA: ", end="", flush=True)
    t0 = time.time()
    r = client.post("/chat", json={"question": QUESTION, "domain": ["D1"], "fresh": True})
    events = _parse_sse(r.text)
    answer = "".join(e["data"]["delta"] for e in events if e["event"] == "token")
    links = next((e["data"]["links"] for e in events if e["event"] == "done"), [])
    print(answer.strip())
    print(f"\nlinks: {links}")
    print(f"(wall {time.time()-t0:.1f}s; note: TestClient buffers — real SSE streams token-by-token)")


if __name__ == "__main__":
    main()
