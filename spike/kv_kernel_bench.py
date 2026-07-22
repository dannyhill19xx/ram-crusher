"""Tight iteration harness for Phase-1 engine work: decode t/s of the fork, DENSE vs
DISK-BACKED sparse-KV, at a real long context. This is a thermally-throttled 8-thread laptop,
so single-shot numbers are unreliable: we run TRIALS interleaved (dense then disk, close in
time -> same thermal state) and report the per-trial RATIO (self-normalizing against throttling)
plus best-of-N absolute t/s. Phase-1 gate: median dense/disk decode ratio <= 1.5x.

Env: KVB_PROMPT, KVB_NCTX(8192), KVB_NGEN(32), KVB_TRIALS(3), KVB_KFRAC(0.10), KVB_MODE(both|dense|disk)
Run: PYTHONIOENCODING=utf-8 python -m spike.kv_kernel_bench
"""
import os
import re
import statistics
import subprocess
import time

import psutil

CLI = "C:/Users/kandr/lc/build/bin/llama-cli.exe"
MODEL = "e:/RAM Crusher/models/qwen2.5-3b-instruct-q4_k_m.gguf"
PROMPT = os.getenv("KVB_PROMPT", "C:/Users/kandr/niah_iter2.txt")
NCTX = int(os.getenv("KVB_NCTX", "8192"))
NGEN = int(os.getenv("KVB_NGEN", "32"))
TRIALS = int(os.getenv("KVB_TRIALS", "3"))
KFRAC = os.getenv("KVB_KFRAC", "0.10")
RCKV = "C:/Users/kandr/rckv"
DISK_ENV = {"RC_KV_DISK": RCKV, "RC_KV_TOPK": "1", "RC_KV_KFRAC": KFRAC, "RC_KV_MAINTAIN": "1"}
if os.getenv("KVB_EVICT", "1") != "0":
    DISK_ENV["RC_KV_EVICT"] = "1"


def run(extra_env):
    for f in (os.listdir(RCKV) if os.path.isdir(RCKV) else []):
        if f.startswith("rckv_"):
            try: os.remove(os.path.join(RCKV, f))
            except Exception: pass
    args = [CLI, "-m", MODEL, "-f", PROMPT, "-c", str(NCTX), "-st", "--no-display-prompt",
            "--temp", "0", "-n", str(NGEN), "-t", "4", "-fa", "off"]
    proc = subprocess.Popen(args, env=dict(os.environ, **extra_env), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                            encoding="utf-8", errors="replace")
    p = psutil.Process(proc.pid)
    peak = 0
    while proc.poll() is None:
        try: peak = max(peak, getattr(p.memory_full_info(), "private", 0))
        except Exception: pass
        time.sleep(0.2)
    out = proc.stdout.read()
    g = re.search(r"Generation:\s*([\d.]+)\s*t/s", out)
    return dict(gen=float(g.group(1)) if g else float("nan"), commit=peak / 1e9, needle="91473" in out)


def main():
    mode = os.getenv("KVB_MODE", "both")
    print(f"=== KV kernel bench | Qwen2.5-3B | -c {NCTX} -n {NGEN} kfrac {KFRAC} | {TRIALS} trials interleaved ===")
    dense, disk, ratios = [], [], []
    for i in range(TRIALS):
        d = run({}) if mode in ("both", "dense") else None
        k = run(DISK_ENV) if mode in ("both", "disk") else None
        if d: dense.append(d)
        if k: disk.append(k)
        r = (d["gen"] / k["gen"]) if (d and k and k["gen"] > 0) else float("nan")
        if d and k: ratios.append(r)
        print(f"  trial {i+1}: dense {d['gen'] if d else float('nan'):>6.2f} t/s | "
              f"disk {k['gen'] if k else float('nan'):>6.2f} t/s (needle {k['needle'] if k else '-'}, "
              f"commit {k['commit'] if k else float('nan'):.2f} GB) | ratio {r:.2f}x")
    if dense: print(f"  BEST dense = {max(x['gen'] for x in dense):.2f} t/s")
    if disk:  print(f"  BEST disk  = {max(x['gen'] for x in disk):.2f} t/s")
    if ratios:
        med = statistics.median(ratios)
        gate = "PASS (<=1.5x)" if med <= 1.5 else "FAIL (>1.5x)"
        print(f"  MEDIAN dense/disk ratio = {med:.2f}x   Phase-1 gate: {gate}")


if __name__ == "__main__":
    main()
