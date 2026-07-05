"""Realistic quality under compression through the RAM Crusher engine:
multi-needle recall, instruction-following, aggregation — at generous vs tight
retrieval budgets. Honest map of where "less but smarter" holds vs breaks.

Loads ONE model (reused across probes — so it scales to a 7B without OOM) and
takes the GGUF path as argv[1] (default 0.5B). Run with free RAM.
  python -m spike.quality_eval [models/qwen2.5-7b-instruct-q4_k_m.gguf]
"""
import os
import sys
import llama_cpp
from calc.ram_crusher_model import ModelProfile
from ramcrusher.store import ContextStore
from ramcrusher.budget import MemoryBudget
from ramcrusher.window import WorkingWindow
from ramcrusher.engine import Engine
from ramcrusher.policy import KnapsackPolicy
from ramcrusher.probes import multineedle_corpus, grade_multineedle, grade_number_only, FILLER

MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"


def main():
    print(f"model: {os.path.basename(MODEL)}", flush=True)
    llm = llama_cpp.Llama(model_path=MODEL, n_ctx=4096, n_threads=8, n_batch=512,
                          flash_attn=True, verbose=False)
    count = lambda s: len(llm.tokenize(s.encode(), add_bos=False))
    gen = lambda p: llm.create_chat_completion(
        messages=[{"role": "user", "content": p}], max_tokens=40,
        temperature=0.0)["choices"][0]["message"]["content"].strip()
    prof = ModelProfile("m", 24, 2, 64, 2.0, os.path.getsize(MODEL))

    # RAM budget must exceed the weights (+ KV headroom); a fixed 2 GB starves a 7B
    # (4.68 GB weights) -> the never-swap guard correctly refuses ALL context -> 0 chunks.
    ram_budget = os.path.getsize(MODEL) + 6e9

    def engine(k, sys_prompt, chunk_tokens=200):
        return Engine(store=ContextStore(chunk_tokens=chunk_tokens, overlap=40),
                      budget=MemoryBudget(ram_budget, prof, 0.1), window=WorkingWindow(),
                      generate=gen, count_tokens=count, k=k, context_cap=4032,
                      policy=KnapsackPolicy(), system_prompt=sys_prompt)

    needles = {"Aurora": 4821, "Borealis": 7364, "Cyclone": 1195}
    print("== multi-needle recall (3 codes in ~50k words) ==", flush=True)
    for k in (12, 2):
        eng = engine(k, "Answer using only the text below.")
        eng.store.ingest([multineedle_corpus(needles, FILLER, 50000)])
        r = eng.answer("List the access codes for Aurora, Borealis, and Cyclone.")
        print(f"  k={k:>2}: recall {grade_multineedle(r.text, needles):.2f}  "
              f"kept {r.kept}/{r.kept + r.dropped}  {r.text[:70]!r}", flush=True)

    print("== instruction-following (answer with ONLY the number) ==", flush=True)
    for k in (12, 2):
        eng = engine(k, "Answer with ONLY the number and nothing else.")
        eng.store.ingest([multineedle_corpus({"Meridian": 48213}, FILLER, 50000)])
        r = eng.answer("What is the access code for Meridian?")
        print(f"  k={k:>2}: obeyed={grade_number_only(r.text)}  {r.text[:50]!r}", flush=True)

    print("== aggregation (retrieve two codes, then add) ==", flush=True)
    eng = engine(12, "Answer using only the text below.")
    eng.store.ingest([multineedle_corpus({"Xi": 100, "Yu": 250}, FILLER, 50000)])
    r = eng.answer("Add the access code for Xi and the access code for Yu. Give the sum.")
    print(f"  sum(=350) present? {'350' in r.text.replace(',', '')}  {r.text[:70]!r}", flush=True)


if __name__ == "__main__":
    main()
