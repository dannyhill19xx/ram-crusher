"""Phase 3: validate the calc memory-bound law across model sizes.

Single-stream decode is memory-bound: tok/s ~= bandwidth / bytes-read-per-token,
and at short context bytes ~= model weights. So across models the effective
bandwidth (weight_bytes * tok/s) should be ~constant on the same box, and tok/s
should scale ~inversely with weight bytes. Measures whichever GGUFs are present
(drop more in models/ and re-run).

7B-q4 (~4.5 GB) will likely SWAP on a 16 GB box (finding F3) and give a
confounded reading — close other apps first, or read it as the RAM-wall data
point. 0.5B/1.5B/3B fit cleanly.
"""
import os
import time
import llama_cpp

CANDIDATES = [
    ("0.5B-q4", "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    ("0.5B-q8", "models/qwen2.5-0.5b-instruct-q8_0.gguf"),
    ("1.5B-q4", "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    ("3B-q4",   "models/qwen2.5-3b-instruct-q4_k_m.gguf"),
    ("7B-q4",   "models/qwen2.5-7b-instruct-q4_k_m.gguf"),
]


def decode_tps(path, ctx=256, gen=24):
    llm = llama_cpp.Llama(model_path=path, n_ctx=ctx + gen + 16, n_threads=8,
                          n_batch=512, flash_attn=True, verbose=False)
    toks = llm.tokenize(("the harbor exported salt and dried fish . " * 200).encode(),
                        add_bos=True)[:ctx]
    llm.reset(); llm.eval(toks)
    t = time.perf_counter()
    for _ in range(gen):
        llm.eval([llm.sample()])
    tps = gen / (time.perf_counter() - t)
    wb = os.path.getsize(path)
    del llm
    return tps, wb


def main():
    present = [(n, p) for n, p in CANDIDATES if os.path.exists(p)]
    if len(present) < 1:
        print("no GGUF models found in models/ — see the download instructions."); return
    print(f"{'model':10} {'weight MB':>9} {'decode tok/s':>12} {'eff BW GB/s':>11}", flush=True)
    rows = []
    for name, path in present:
        tps, wb = decode_tps(path)
        rows.append((name, wb, tps, wb * tps / 1e9))
        print(f"{name:10} {wb/1e6:>9.0f} {tps:>12.2f} {wb*tps/1e9:>11.2f}", flush=True)
    if len(rows) >= 2:
        small, large = rows[0], rows[-1]
        print(f"\nweight ratio {large[0]}/{small[0]} = {large[1]/small[1]:.2f}x", flush=True)
        print(f"tok/s ratio  {small[0]}/{large[0]} = {small[2]/large[2]:.2f}x   "
              f"(memory-bound law predicts ~= weight ratio)", flush=True)
        print(f"eff-bandwidth agreement = {large[3]/small[3]:.2f}  (law holds if ~1.0)", flush=True)


if __name__ == "__main__":
    main()
