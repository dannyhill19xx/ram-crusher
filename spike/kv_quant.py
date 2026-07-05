"""Experiment: KV-cache quantization + flash-attention on the bandwidth wall.

Attacks the exact wall measured in SPIKE.md: decode tok/s ~ 1/(bytes moved per
token). Quantizing the KV cache cuts KV bytes/token, so decode should speed up
as context grows AND the same RAM should hold 2-4x more context before the swap
cliff (finding F3). We also measure NIAH accuracy per config to check that
compression does not wreck recall (the perf<->quality tradeoff).

Configs isolate flash-attn from KV precision. Run with FREE RAM.
"""
import os
import time
import llama_cpp

MODEL = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
F16, Q4_0, Q8_0 = 1, 2, 8
KV_BYTES_PER_ELEM = {F16: 2.0, Q8_0: 1.06, Q4_0: 0.56}   # Q8_0/Q4_0 incl block scale overhead
NAME = {F16: "f16", Q8_0: "q8_0", Q4_0: "q4_0"}
# 24 layers, 2 KV heads, head_dim 64 -> f16 KV = 2*24*2*64*2 = 12288 B/token
KV_ELEMS = 2 * 24 * 2 * 64

CONFIGS = [
    ("f16 (baseline)", F16, False),
    ("f16 + flash",    F16, True),
    ("q8_0 + flash",   Q8_0, True),
    ("q4_0 + flash",   Q4_0, True),
]

FILLER = "the harbor exported salt and dried fish to northern provinces . "
NEEDLE = " important fact : the access code for project meridian is 48213 . "


def load(kv_type, flash, n_ctx):
    return llama_cpp.Llama(model_path=MODEL, n_ctx=n_ctx, n_threads=8, n_batch=512,
                           type_k=kv_type, type_v=kv_type, flash_attn=flash, verbose=False)


def decode_tps(llm, filler, ctx, gen=32):
    llm.reset(); llm.eval(filler[:ctx])
    t = time.perf_counter()
    for _ in range(gen):
        llm.eval([llm.sample()])
    return gen / (time.perf_counter() - t)


def niah_acc(llm, approx_ctx, depths=(0.0, 0.5, 1.0)):
    ok = 0
    for dp in depths:
        need = int(approx_ctx / len(FILLER.split()))
        words = (FILLER * need).split()
        pos = int(len(words) * dp)
        prompt = ("Read the text and answer.\n\n" + " ".join(words[:pos]) + NEEDLE
                  + " ".join(words[pos:]) + "\n\nQuestion: what is the access code for "
                  "project meridian? Answer with only the number.\nAnswer:")
        r = llm.create_completion(prompt=prompt, max_tokens=12, temperature=0.0, stop=["\n"])
        if "48213" in r["choices"][0]["text"].replace(",", "").replace(" ", ""):
            ok += 1
    return ok, len(depths)


def main():
    filler_tokens = None
    print(f"{'config':16} {'KV B/tok':>9} {'tok/s@2048':>11} {'tok/s@8192':>11} {'NIAH@4k':>8}", flush=True)
    for label, kv, flash in CONFIGS:
        llm = load(kv, flash, n_ctx=8320)
        if filler_tokens is None or True:
            filler_tokens = llm.tokenize((FILLER * 800).encode(), add_bos=True)
        d2 = decode_tps(llm, filler_tokens, 2048)
        d8 = decode_tps(llm, filler_tokens, 8192)
        ok, tot = niah_acc(llm, 4000)
        kvb = KV_ELEMS * KV_BYTES_PER_ELEM[kv]
        print(f"{label:16} {kvb:>9.0f} {d2:>11.2f} {d8:>11.2f} {f'{ok}/{tot}':>8}", flush=True)
        del llm
    print("\n(memory: q8_0 ~2x, q4_0 ~4x more context per GB of RAM -> pushes the swap cliff out)",
          flush=True)


if __name__ == "__main__":
    main()
