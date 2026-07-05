"""Method-C empirical spike: measure real prefill/decode tok/s vs context length
on CPU via llama-cpp-python, to validate & calibrate the calc/ model.

Overhead-robust metric: decode time-per-token t(L) = c0 + kv_bytes(L)/BW_kv.
Fitting t(L) vs L gives a slope that isolates KV bandwidth (independent of the
fixed Python/FFI/weight-read overhead c0). For a memoryless model (RWKV/SSM)
the slope should be ~0 — the "flat across N" prediction.

Usage:
  python -m spike.bench --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
    --label qwen0.5b --ctxs 1024,4096,8192,16384,32768 --gen 48 \
    --n_layers 24 --n_kv_heads 2 --head_dim 64 --kv_dtype_bytes 2
"""
import argparse
import json
import os
import time

import llama_cpp


def build_filler(llm, max_len):
    base = llm.tokenize(("The quick brown fox jumps over the lazy dog. " * 4000).encode(),
                        add_bos=True)
    while len(base) < max_len + 8:
        base = base + base
    return base


def measure(llm, tokens, ctx_len, n_gen):
    """Return (prefill_tps, decode_tps, t_decode_per_token_s)."""
    prompt = tokens[:ctx_len]
    llm.reset()
    t0 = time.perf_counter()
    llm.eval(prompt)
    t1 = time.perf_counter()
    prefill_tps = ctx_len / (t1 - t0)
    # decode n_gen tokens greedily; time the whole loop
    t2 = time.perf_counter()
    for _ in range(n_gen):
        tok = llm.sample()
        llm.eval([tok])
    t3 = time.perf_counter()
    decode_tps = n_gen / (t3 - t2)
    return prefill_tps, decode_tps, (t3 - t2) / n_gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctxs", default="1024,4096,8192,16384,32768")
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, required=True)
    ap.add_argument("--n_kv_heads", type=int, required=True)
    ap.add_argument("--head_dim", type=int, required=True)
    ap.add_argument("--kv_dtype_bytes", type=float, default=2.0)
    ap.add_argument("--recurrent", action="store_true",
                    help="model has no growing KV (RWKV/SSM) — kv_bytes reported as 0")
    args = ap.parse_args()

    ctxs = [int(x) for x in args.ctxs.split(",")]
    n_ctx = max(ctxs) + args.gen + 16

    print(f"[{args.label}] loading {os.path.basename(args.model)} (n_ctx={n_ctx})...")
    t = time.perf_counter()
    llm = llama_cpp.Llama(model_path=args.model, n_ctx=n_ctx, n_threads=args.threads,
                          n_batch=512, verbose=False)
    print(f"  loaded in {time.perf_counter()-t:.1f}s")

    filler = build_filler(llm, max(ctxs))
    # warmup (compile kernels / touch buffers) — excluded from measurement
    llm.reset(); llm.eval(filler[:64]); llm.sample()

    def kv_bytes(L):
        if args.recurrent:
            return 0
        return 2 * args.n_layers * args.n_kv_heads * args.head_dim * L * args.kv_dtype_bytes

    os.makedirs("spike/results", exist_ok=True)
    out = f"spike/results/{args.label}.json"
    meta = {"label": args.label, "model": os.path.basename(args.model),
            "threads": args.threads, "gen": args.gen, "recurrent": args.recurrent,
            "n_layers": args.n_layers, "n_kv_heads": args.n_kv_heads,
            "head_dim": args.head_dim, "kv_dtype_bytes": args.kv_dtype_bytes,
            "weight_file_bytes": os.path.getsize(args.model), "rows": []}

    print(f"  {'ctx':>8} {'prefill tok/s':>14} {'decode tok/s':>13} {'t_dec ms/tok':>13} {'KV MiB':>9}",
          flush=True)
    for L in ctxs:
        p, d, tpt = measure(llm, filler, L, args.gen)
        kv = kv_bytes(L)
        meta["rows"].append({"ctx": L, "prefill_tps": p, "decode_tps": d,
                             "t_decode_s": tpt, "kv_bytes": kv})
        print(f"  {L:>8} {p:>14.1f} {d:>13.2f} {tpt*1000:>13.2f} {kv/2**20:>9.1f}", flush=True)
        with open(out, "w", encoding="utf-8") as f:   # incremental: survive interruption
            json.dump(meta, f, indent=2)
    print(f"  wrote {out}", flush=True)


if __name__ == "__main__":
    main()
