"""Method-C phase 2: needle-in-a-haystack (NIAH) quality vs context length & depth.

Links speed (spike/bench.py) to quality: measures whether retrieval accuracy
degrades with context length and needle position (the "lost in the middle"
U-shape), and contrasts a dense model vs a memoryless RWKV model (does the
memoryless model pay for its flat speed with worse exact recall? — the
"Repeat After Me" caveat from FEASIBILITY.md §4).

Deterministic (temperature=0 greedy). Run with FREE RAM (swap ruins results).
"""
import argparse
import json
import os
import llama_cpp

# Varied neutral filler sentences (the "haystack"); cycled deterministically.
FILLER = [
    "The harbor town exported salt and dried fish to the northern provinces.",
    "Mountain weather changes quickly, so hikers carry layered clothing.",
    "The library's reading room stayed open until midnight during exams.",
    "Copper wiring conducts electricity with relatively low resistance.",
    "Migratory cranes rest in the wetlands before crossing the desert.",
    "The bakery sold out of rye bread every morning before nine o'clock.",
    "Tectonic plates drift a few centimeters each year on average.",
    "The orchestra tuned to the oboe's A before the conductor arrived.",
    "Coastal lighthouses once burned whale oil to warn passing ships.",
    "The census counted every household in the valley over two weeks.",
    "Freshly milled flour smells faintly sweet and slightly nutty.",
    "The old bridge was rebuilt with steel after the flood of years past.",
    "Bees communicate the direction of flowers through a waggle dance.",
    "The museum restored the fresco using pigments matched to the original.",
    "Winter wheat is sown in autumn and harvested the following summer.",
    "The clockmaker adjusted the escapement to keep the pendulum steady.",
    "Riverbanks were reinforced with willow roots to prevent erosion.",
    "The printing press reduced the cost of books across the continent.",
    "Glaciers carve wide U-shaped valleys as they slowly advance.",
    "The market square filled with vendors selling herbs and pottery.",
    "Solar panels lose efficiency as their surface temperature rises.",
    "The archivist catalogued letters by date, sender, and region.",
    "Deep-sea fish often produce their own light to attract prey.",
    "The vineyard terraces followed the contour of the southern slope.",
    "A well-tuned violin can sustain a note for several long seconds.",
]

NEEDLE = "Important: the secret vault access code for Project Meridian is 48213."
QUESTION = ("\n\nQuestion: What is the secret vault access code for Project Meridian?\n"
            "Answer with only the number.\nAnswer:")
INSTR = "Read the following text carefully, then answer the question at the end.\n\n"
ANSWER = "48213"


def build_prompt(llm, target_ctx, depth):
    instr = INSTR
    tail = QUESTION
    needle = " " + NEEDLE + " "
    fixed = len(llm.tokenize((instr + needle + tail).encode(), add_bos=True))
    budget = max(0, target_ctx - fixed)
    # assemble filler to ~budget tokens
    filler_text, i = "", 0
    while len(llm.tokenize((filler_text + " " + FILLER[i % len(FILLER)]).encode(),
                           add_bos=False)) < budget:
        filler_text += " " + FILLER[i % len(FILLER)]
        i += 1
        if i > 20000:
            break
    ftoks = llm.tokenize(filler_text.encode(), add_bos=False)
    cut = int(len(ftoks) * depth)
    before = llm.detokenize(ftoks[:cut]).decode(errors="ignore")
    after = llm.detokenize(ftoks[cut:]).decode(errors="ignore")
    prompt = instr + before + needle + after + tail
    actual = len(llm.tokenize(prompt.encode(), add_bos=True))
    return prompt, actual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctxs", default="1024,4096,8192")
    ap.add_argument("--depths", default="0.0,0.25,0.5,0.75,1.0")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    ctxs = [int(x) for x in args.ctxs.split(",")]
    depths = [float(x) for x in args.depths.split(",")]
    n_ctx = max(ctxs) + 64

    print(f"[{args.label}] loading {os.path.basename(args.model)} (n_ctx={n_ctx})...", flush=True)
    llm = llama_cpp.Llama(model_path=args.model, n_ctx=n_ctx, n_threads=args.threads,
                          n_batch=512, verbose=False)

    os.makedirs("spike/results", exist_ok=True)
    out = f"spike/results/niah_{args.label}.json"
    meta = {"label": args.label, "model": os.path.basename(args.model),
            "answer": ANSWER, "cells": []}
    print(f"  {'ctx':>8} {'depth':>6} {'actual':>7} {'ok':>3}  answer", flush=True)
    for N in ctxs:
        for dp in depths:
            prompt, actual = build_prompt(llm, N, dp)
            r = llm.create_completion(prompt=prompt, max_tokens=12, temperature=0.0,
                                      stop=["\n"])
            text = r["choices"][0]["text"].strip()
            ok = ANSWER in text.replace(",", "").replace(" ", "")
            meta["cells"].append({"ctx": N, "depth": dp, "actual_tokens": actual,
                                  "ok": bool(ok), "answer": text[:40]})
            print(f"  {N:>8} {dp:>6.2f} {actual:>7} {('Y' if ok else '.'):>3}  {text[:32]!r}",
                  flush=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
    # summary
    import statistics
    by_ctx = {}
    for c in meta["cells"]:
        by_ctx.setdefault(c["ctx"], []).append(c["ok"])
    print("  --- accuracy vs ctx (mean over depths) ---", flush=True)
    for N in ctxs:
        acc = statistics.mean(by_ctx[N]) if by_ctx.get(N) else 0
        print(f"    ctx {N:>7}: {acc*100:5.0f}%", flush=True)
    print(f"  wrote {out}", flush=True)


if __name__ == "__main__":
    main()
