"""Realistic quality under compression on the real 0.5B, through the RAM Crusher
engine: multi-needle recall, instruction-following, aggregation — at generous vs
tight retrieval budgets. Honest map of where "less but smarter" holds vs breaks
(the risk from "The Pitfalls of KV Cache Compression"). Run with free RAM."""
import os
import llama_cpp
from calc.ram_crusher_model import ModelProfile
from ramcrusher.store import ContextStore
from ramcrusher.budget import MemoryBudget
from ramcrusher.window import WorkingWindow
from ramcrusher.engine import Engine
from ramcrusher.policy import KnapsackPolicy
from ramcrusher.probes import multineedle_corpus, grade_multineedle, grade_number_only, FILLER

MODEL = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"


def make_engine(k, sys_prompt, chunk_tokens=200):
    llm = llama_cpp.Llama(model_path=MODEL, n_ctx=4096, n_threads=8, n_batch=512,
                          flash_attn=True, verbose=False)
    count = lambda s: len(llm.tokenize(s.encode(), add_bos=False))
    # Use the model's CHAT TEMPLATE (not raw completion) — instruct models need it to
    # obey instructions; raw completion makes them ramble (SPIKE.md phase 5 finding).
    gen = lambda p: llm.create_chat_completion(
        messages=[{"role": "user", "content": p}], max_tokens=40,
        temperature=0.0)["choices"][0]["message"]["content"].strip()
    model = ModelProfile("q", 24, 2, 64, 2.0, os.path.getsize(MODEL))
    return Engine(store=ContextStore(chunk_tokens=chunk_tokens, overlap=40),
                  budget=MemoryBudget(2e9, model, 0.1), window=WorkingWindow(),
                  generate=gen, count_tokens=count, k=k, context_cap=4032,
                  policy=KnapsackPolicy(), system_prompt=sys_prompt)


def main():
    needles = {"Aurora": 4821, "Borealis": 7364, "Cyclone": 1195}
    print("== multi-needle recall (3 codes buried in ~50k words) ==", flush=True)
    for k in (12, 2):
        eng = make_engine(k, "Answer using only the text below.")
        eng.store.ingest([multineedle_corpus(needles, FILLER, 50000)])
        r = eng.answer("List the access codes for Aurora, Borealis, and Cyclone.")
        print(f"  k={k:>2}: recall {grade_multineedle(r.text, needles):.2f}  "
              f"kept {r.kept}/{r.kept + r.dropped}  {r.text[:64]!r}", flush=True)

    print("== instruction-following (system: answer with ONLY the number) ==", flush=True)
    for k in (12, 2):
        eng = make_engine(k, "Answer with ONLY the number and nothing else.")
        eng.store.ingest([multineedle_corpus({"Meridian": 48213}, FILLER, 50000)])
        r = eng.answer("What is the access code for Meridian?")
        print(f"  k={k:>2}: obeyed={grade_number_only(r.text)}  {r.text[:50]!r}", flush=True)

    print("== aggregation (retrieve two codes, then add) ==", flush=True)
    eng = make_engine(12, "Answer using only the text below.")
    eng.store.ingest([multineedle_corpus({"Xi": 100, "Yu": 250}, FILLER, 50000)])
    r = eng.answer("Add the access code for Xi and the access code for Yu. Give the sum.")
    print(f"  sum(=350) present? {'350' in r.text.replace(',', '')}  {r.text[:64]!r}", flush=True)


if __name__ == "__main__":
    main()
