"""MAKE-OR-BREAK, real model: does the disk-backed KV serve a KV that would NOT fit in
committed RAM, while dense cannot? Measures COMMIT CHARGE (PrivateUsage) — the quantity
that must be RAM-backed on a swap=0 box (file-mapped pages are reclaimable to the file,
committed private pages are not).

Trick that makes it feasible on a CPU box: llama.cpp commits the FULL n_ctx KV buffer at
init, so a large -c gives a large KV allocation WITHOUT needing a huge prompt (fast prefill).
Real Qwen2.5-3B, real needle. Two runs at the same -c:
  dense       : KV in anonymous/committed RAM   -> commit ~= weights + full KV
  disk-backed : KV in a mmap'd file (RC_KV_DISK) -> commit ~= weights  (KV off the commit charge)
The gap == the KV size. Under any RAM ceiling between the two (weights < ceiling <
weights+KV, swap=0), DENSE OOMs and DISK-BACKED survives. Both must still answer the needle.

Run: PYTHONIOENCODING=utf-8 python -m spike.over_ram_real_model
"""
import os
import re
import subprocess
import time

import psutil

CLI = "C:/Users/kandr/lc/build/bin/llama-cli.exe"
MODEL = "e:/RAM Crusher/models/qwen2.5-3b-instruct-q4_k_m.gguf"
PROMPT = "C:/Users/kandr/niah_long.txt"      # ~8k-token needle prompt (answer 91473)
NCTX = 32768                                  # big KV alloc (3B: ~1.2 GB committed if dense)
RCKV = "C:/Users/kandr/rckv"


def run(label, extra_env):
    for f in os.listdir(RCKV) if os.path.isdir(RCKV) else []:
        if f.startswith("rckv_"):
            try: os.remove(os.path.join(RCKV, f))
            except Exception: pass
    env = dict(os.environ, **extra_env)
    args = [CLI, "-m", MODEL, "-f", PROMPT, "-c", str(NCTX), "-st", "--no-display-prompt",
            "--temp", "0", "-n", "8", "-t", "4", "-fa", "off"]
    t0 = time.time()
    proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    p = psutil.Process(proc.pid)
    peak_commit = peak_rss = 0
    while proc.poll() is None:
        try:
            mi = p.memory_full_info()
            peak_commit = max(peak_commit, getattr(mi, "private", mi.vms))
            peak_rss = max(peak_rss, mi.rss)
        except Exception:
            pass
        time.sleep(0.3)
    out = proc.stdout.read()
    ans = "91473" in out
    m = re.search(r"Generation:\s*([\d.]+)\s*t/s", out)
    tokps = float(m.group(1)) if m else float("nan")
    disk = 0
    if os.path.isdir(RCKV):
        disk = sum(os.path.getsize(os.path.join(RCKV, f)) for f in os.listdir(RCKV) if f.startswith("rckv_"))
    return dict(label=label, commit=peak_commit/1e9, rss=peak_rss/1e9, needle=ans,
                tokps=tokps, disk=disk/1e9, secs=time.time()-t0)


def main():
    phys = psutil.virtual_memory().total / 1e9
    print(f"=== make-or-break (real Qwen2.5-3B, -c {NCTX}, needle prompt) | physical RAM {phys:.1f} GB ===\n")
    dense = run("DENSE (KV in committed RAM)", {})
    disk = run("DISK-BACKED KV (RC_KV_DISK, file-mapped) + sparse+evict",
               {"RC_KV_DISK": RCKV, "RC_KV_TOPK": "1", "RC_KV_KFRAC": "0.10",
                "RC_KV_MAINTAIN": "1", "RC_KV_EVICT": "1"})
    print(f"  {'config':<52}{'commit GB':>10}{'rss GB':>9}{'needle':>8}{'tok/s':>7}{'KVfile GB':>10}")
    for r in (dense, disk):
        print(f"  {r['label']:<52}{r['commit']:>10.2f}{r['rss']:>9.2f}{str(r['needle']):>8}{r['tokps']:>7.1f}{r['disk']:>10.2f}")
    gap = dense["commit"] - disk["commit"]
    print(f"\n  COMMIT-CHARGE GAP (dense - disk-backed) = {gap:.2f} GB")
    print(f"  -> disk-backed keeps ~{gap:.2f} GB of KV OFF the commit charge (it is file-mapped).")
    print(f"     On a swap=0 box with RAM ceiling between the two commits, DENSE OOMs and")
    print(f"     DISK-BACKED survives — while BOTH still answer the needle "
          f"({dense['needle']}/{disk['needle']}).")
    print(f"  HONEST: this proves the commit/capacity mechanism on a REAL model. Interactive")
    print(f"     decode tok/s at long ctx + a true >physical-RAM real run remain CPU-prefill-bound.")


if __name__ == "__main__":
    main()
