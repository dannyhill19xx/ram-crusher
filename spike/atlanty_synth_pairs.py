"""Lever 2 — sovereign fine-tuning DATA ENGINE for a reranker. QuePasa's edge is a reranker
FINE-TUNED on customer data; we can't buy that, but we can GENERATE the training pairs with our
own LLM: for each club chunk, ask the model for natural resident questions it answers -> (query,
positive ref_id) pairs. Hard negatives = other chunks. Feed these to a CrossEncoder fine-tune
(sentence-transformers) to get a sovereign, RU-tuned reranker that beats the off-the-shelf one
(which we measured HURTS: recall@3 1.00->0.67). On a real club index this is the gap-closer;
here it demonstrates the engine on a few chunks.

Run: PYTHONIOENCODING=utf-8 python -m spike.atlanty_synth_pairs
"""
from service.config import RagConfig
from integrations.atlanty.etl import build_docs
from service.llm import Streamer, make_stream_fn
from spike.atlanty_retrieval_eval import CORPUS

_SYS = ("Ты помогаешь готовить обучающие данные для поиска по базе бизнес-клуба. "
        "По тексту сгенерируй 3 коротких естественных вопроса резидента, на которые этот текст "
        "прямо отвечает. По одному вопросу на строке, без нумерации, только вопросы.")


def gen_queries(streamer, text, max_tokens=80):
    out = "".join(streamer.stream(_SYS, text, "Сгенерируй вопросы.", max_tokens))
    qs = []
    for line in out.splitlines():
        line = line.strip(" -–•0123456789.").strip()
        if len(line) > 8 and "?" in line:
            qs.append(line)
    return qs[:3]


def main():
    cfg = RagConfig(model_key="qwen2.5-3b", model_path="models/qwen2.5-3b-instruct-q4_k_m.gguf",
                    n_ctx=1024, max_tokens=80)
    streamer = Streamer(make_stream_fn(cfg=cfg))
    docs = build_docs(CORPUS)[:5]        # a handful, to demonstrate the engine
    pairs = []
    for d in docs:
        for q in gen_queries(streamer, d["text"]):
            pairs.append((q, d["ref_id"], d["kind"]))
    print(f"  generated {len(pairs)} (query -> positive) pairs from {len(docs)} chunks:\n")
    for q, ref, kind in pairs:
        print(f"    [{kind}:{ref}]  {q}")
    print("\n  NEXT (real data): run over the full club index -> thousands of pairs; add hard")
    print("  negatives (top BM25 non-answers); fine-tune a CrossEncoder (sentence-transformers,")
    print("  base bge-reranker-v2-m3) -> a sovereign RU reranker. Enable via RAG_RERANK=1.")


if __name__ == "__main__":
    main()
