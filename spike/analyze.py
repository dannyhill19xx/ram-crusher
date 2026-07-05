"""Analyze spike results: fit decode time-per-token vs context length, back out
the effective incremental per-context-token cost (KV bandwidth + attention
compute), and contrast dense (rising) vs recurrent/RWKV (flat).

t_decode(L) = c0 + m * L   where, for attention models,
  m ≈ d/dL [ kv_bytes(L) / BW_eff + attn_compute(L) ]  (both linear in L)
so m isolates the context-growth cost and c0 the fixed weight-read+overhead.
For a recurrent model (no growing KV) m ≈ 0 — the "flat across N" prediction.
"""
import glob
import json
import os


def linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    m = sxy / sxx if sxx else 0.0
    c = my - m * mx
    # R^2
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (m * x + c)) ** 2 for x, y in zip(xs, ys))
    r2 = 1 - ss_res / ss_tot if ss_tot else 1.0
    return m, c, r2


def main():
    files = sorted(glob.glob("spike/results/*.json"))
    if not files:
        print("no results yet"); return
    print(f"{'label':14} {'model':40} {'decode@min':>10} {'decode@max':>10} {'slope µs/ctx-tok':>16} {'R²':>6} {'BW_eff GB/s':>11} {'verdict'}")
    for fp in files:
        d = json.load(open(fp, encoding="utf-8"))
        rows = d["rows"]
        if len(rows) < 2:
            print(f"{d['label']:14} {d['model'][:40]:40}  <2 rows"); continue
        xs = [r["ctx"] for r in rows]
        ys = [r["t_decode_s"] for r in rows]
        m, c, r2 = linfit(xs, ys)              # m: seconds per context-token
        dmin, dmax = rows[0]["decode_tps"], rows[-1]["decode_tps"]
        recurrent = d.get("recurrent")
        # effective incremental bandwidth from slope (attention models only)
        B = 2 * d["n_layers"] * d["n_kv_heads"] * d["head_dim"] * d["kv_dtype_bytes"]  # kv bytes / ctx-token
        bw = (B / m / 1e9) if (m > 0 and not recurrent) else float("nan")
        drop = (1 - dmax / dmin) * 100
        if recurrent:
            verdict = f"FLAT ok (decode {dmin:.1f}->{dmax:.1f}, {drop:+.0f}%)"
        else:
            verdict = f"declines {drop:.0f}% (KV throttles decode)"
        print(f"{d['label']:14} {d['model'][:40]:40} {dmin:>10.2f} {dmax:>10.2f} {m*1e6:>16.3f} {r2:>6.3f} {bw:>11.2f} {verdict}")

    # detailed per-file table
    for fp in files:
        d = json.load(open(fp, encoding="utf-8"))
        print(f"\n--- {d['label']} ({d['model']}) recurrent={d.get('recurrent')} threads={d['threads']} ---")
        print(f"  {'ctx':>8} {'prefill t/s':>12} {'decode t/s':>11} {'ms/tok':>9} {'KV MiB':>9}")
        for r in d["rows"]:
            print(f"  {r['ctx']:>8} {r['prefill_tps']:>12.1f} {r['decode_tps']:>11.2f} "
                  f"{r['t_decode_s']*1000:>9.2f} {r['kv_bytes']/2**20:>9.1f}")


if __name__ == "__main__":
    main()
