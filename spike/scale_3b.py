"""Phase 3: validate the calc memory-bound law at 6x the model size.

The calc model says single-stream decode is memory-bound: tok/s ~= bandwidth /
bytes-read-per-token, and at short context bytes ~= model weights. So a bigger
model should be slower in inverse proportion to its weight bytes, at the SAME
effective bandwidth on the same box. We measure decode tok/s for the 0.5B and the
3B (both q4, flash-attn), back out effective bandwidth = weight_bytes * tok/s for
each, and check they agree (law holds) — validating the model beyond 0.5B.

7B-q4 (~4.5 GB) would swap on this 16 GB box (finding F3) and give a confounded
reading, so we scale to the largest model that fits cleanly (3B).
"""
import os
import time
import llama_cpp

M05 = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
M3 = "models/qwen2.5-3b-instruct-q4_k_m.gguf"


def decode_tps(path, ctx=256, gen=24):
    llm = llama_cpp.Llama(model_path=path, n_ctx=ctx + gen + 16, n_threads=8,
                          n_batch=512, flash_attn=True, verbose=False)
    toks = llm.tokenize(("the harbor exported salt and dried fish . " * 200).encode(),
                        add_bos=True)[:ctx]
    llm.reset(); llm.eval(toks)                      # prefill (excluded)
    t = time.perf_counter()
    for _ in range(gen):
        llm.eval([llm.sample()])
    tps = gen / (time.perf_counter() - t)
    wb = os.path.getsize(path)
    del llm
    return tps, wb


def main():
    print(f"{'model':10} {'weight MB':>9} {'decode tok/s':>12} {'eff BW GB/s':>11}")
    rows = []
    for name, path in (("0.5B", M05), ("3B", M3)):
        tps, wb = decode_tps(path)
        bw = wb * tps / 1e9                          # bytes read/token * tok/s ~= effective bandwidth
        rows.append((name, wb, tps, bw))
        print(f"{name:10} {wb/1e6:>9.0f} {tps:>12.2f} {bw:>11.2f}", flush=True)
    (_, wb0, tps0, bw0), (_, wb3, tps3, bw3) = rows
    print(f"\nweight ratio 3B/0.5B  = {wb3/wb0:.2f}x")
    print(f"tok/s ratio  0.5B/3B  = {tps0/tps3:.2f}x   (law predicts ~= weight ratio)")
    print(f"eff-bandwidth agreement (3B/0.5B) = {bw3/bw0:.2f}  (memory-bound law holds if ~1.0)")


if __name__ == "__main__":
    main()
