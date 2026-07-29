"""HONEST direct RAM benchmark vs stock llama.cpp — answers "% lower RAM, relative to what".

Measures PEAK COMMIT CHARGE (Windows PrivateUsage — the bytes that must be RAM-backed on a
swap=0 box; mmap'd file pages don't count) for the SAME model + same -c, three ways:

  A. STOCK llama.cpp        : llama-cpp-python 0.3.22 (upstream, unpatched) in a subprocess
  B. FORK DENSE (control)   : ~/lc llama-cli.exe with NO RC_KV env -> upstream code path
  C. FORK DISK-BACKED       : ~/lc llama-cli.exe with RC_KV_DISK=... -> KV mmap'd to NVMe

B vs A validates that the fork's dense path == real llama.cpp (no inflated baseline). The headline
is C vs A: how much less RAM the disk-backed KV needs than stock llama.cpp, on identical work.
Everything is measured (subprocess + psutil peak PrivateUsage), nothing asserted.

vLLM is intentionally NOT benchmarked: it targets GPU (CPU backend is experimental) and this box has
no GPU + swap=0 — not a faithful comparison. Scope is llama.cpp, the actual production backend.

Run: PYTHONIOENCODING=utf-8 python -m spike.over_ram_vs_llamacpp
"""
import os
import re
import subprocess
import sys
import time

import psutil

CLI = "C:/Users/kandr/lc/build/bin/llama-cli.exe"
MODEL = "e:/RAM Crusher/models/qwen2.5-3b-instruct-q4_k_m.gguf"
PROMPT = "C:/Users/kandr/niah_long.txt"      # ~8k-token needle prompt (answer 91473)
NCTX = 32768
NGEN = 8
NTHREADS = 4
RCKV = "C:/Users/kandr/rckv"


def _watch(proc):
    """Poll a child process for peak commit charge (PrivateUsage) and RSS until it exits."""
    p = psutil.Process(proc.pid)
    peak_commit = peak_rss = 0
    while proc.poll() is None:
        try:
            mi = p.memory_full_info()
            peak_commit = max(peak_commit, getattr(mi, "private", mi.vms))
            peak_rss = max(peak_rss, mi.rss)
        except Exception:
            pass
        time.sleep(0.2)
    return peak_commit, peak_rss


def run_cli(label, extra_env):
    for f in (os.listdir(RCKV) if os.path.isdir(RCKV) else []):
        if f.startswith("rckv_"):
            try: os.remove(os.path.join(RCKV, f))
            except Exception: pass
    env = dict(os.environ, **extra_env)
    args = [CLI, "-m", MODEL, "-f", PROMPT, "-c", str(NCTX), "-st", "--no-display-prompt",
            "--temp", "0", "-n", str(NGEN), "-t", str(NTHREADS), "-fa", "off"]
    t0 = time.time()
    proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    commit, rss = _watch(proc)
    out = proc.stdout.read()
    m = re.search(r"Generation:\s*([\d.]+)\s*t/s", out)
    tokps = float(m.group(1)) if m else float("nan")
    disk = 0
    if os.path.isdir(RCKV):
        disk = sum(os.path.getsize(os.path.join(RCKV, f)) for f in os.listdir(RCKV) if f.startswith("rckv_"))
    return dict(label=label, commit=commit/1e9, rss=rss/1e9, needle="91473" in out,
                tokps=tokps, disk=disk/1e9, secs=time.time()-t0)


_CHILD = r'''
import time, sys
import llama_cpp
llm = llama_cpp.Llama(model_path=r"{model}", n_ctx={nctx}, n_threads={nthreads},
                      flash_attn=False, verbose=False)
prompt = open(r"{prompt}", encoding="utf-8").read()
t0 = time.time()
out = llm(prompt, max_tokens={ngen}, temperature=0.0)
dt = time.time() - t0
txt = out["choices"][0]["text"]
print("NEEDLE", "91473" in txt, flush=True)
print("WALL_TPS", round({ngen}/dt, 2), flush=True)   # incl. prefill; RAM is the headline, not this
'''


def run_pyllama(label):
    child = _CHILD.format(model=MODEL, nctx=NCTX, nthreads=NTHREADS, prompt=PROMPT, ngen=NGEN)
    proc = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                            encoding="utf-8", errors="replace")
    t0 = time.time()
    commit, rss = _watch(proc)
    out = proc.stdout.read()
    m = re.search(r"WALL_TPS\s+([\d.]+)", out)
    return dict(label=label, commit=commit/1e9, rss=rss/1e9,
                needle="NEEDLE True" in out, tokps=float(m.group(1)) if m else float("nan"),
                disk=0.0, secs=time.time()-t0)


def main():
    phys = psutil.virtual_memory().total / 1e9
    print(f"=== RAM vs stock llama.cpp | Qwen2.5-3B q4 | -c {NCTX} | needle | phys RAM {phys:.1f} GB ===\n")
    a = run_pyllama("A. STOCK llama.cpp (llama-cpp-python 0.3.22)")
    b = run_cli("B. FORK DENSE (RC off = upstream path, control)", {})
    c = run_cli("C. FORK DISK-BACKED KV (RC_KV_DISK, file-mapped)",
                {"RC_KV_DISK": RCKV, "RC_KV_TOPK": "1", "RC_KV_KFRAC": "0.10",
                 "RC_KV_MAINTAIN": "1", "RC_KV_EVICT": "1"})
    print(f"  {'config':<50}{'commit GB':>10}{'rss GB':>9}{'needle':>8}{'t/s':>7}{'KVfile GB':>10}")
    for r in (a, b, c):
        print(f"  {r['label']:<50}{r['commit']:>10.2f}{r['rss']:>9.2f}{str(r['needle']):>8}"
              f"{r['tokps']:>7.1f}{r['disk']:>10.2f}")

    def pct(base, x): return 100.0 * (base - x) / base if base else float("nan")
    print(f"\n  CONTROL   fork-DENSE vs stock llama.cpp commit: {b['commit']:.2f} vs {a['commit']:.2f} GB"
          f"  (Δ {pct(a['commit'], b['commit']):+.1f}% — should be ~0 if fork dense == upstream)")
    print(f"  HEADLINE  disk-backed vs STOCK llama.cpp        : {c['commit']:.2f} vs {a['commit']:.2f} GB"
          f"  -> {pct(a['commit'], c['commit']):.1f}% LESS committed RAM")
    print(f"            disk-backed vs fork-DENSE             : {c['commit']:.2f} vs {b['commit']:.2f} GB"
          f"  -> {pct(b['commit'], c['commit']):.1f}% LESS")
    print(f"\n  HONEST: RAM win is the KV moved to NVMe ({c['disk']:.2f} GB file). Cost = decode t/s"
          f" ({c['tokps']:.1f} vs {b['tokps']:.1f}). vLLM not benchmarked (GPU-oriented; no GPU here).")


if __name__ == "__main__":
    main()
