"""The 'break' in make-or-break, demonstrated: put a hard RAM COMMIT CEILING (Win32 Job
Object JOB_OBJECT_LIMIT_PROCESS_MEMORY) between the dense and disk-backed commit charges
measured in over_ram_real_model.py (dense 3.95 GB, disk-backed 2.76 GB). Under the ceiling:
  DENSE       -> the KV commit exceeds the ceiling -> allocation denied -> OOM/fail, NO needle.
  DISK-BACKED -> KV is file-mapped (off commit) -> stays under the ceiling -> serves the needle.
This is the swap=0 OOM-vs-survive contrast on a REAL model, demonstrated (not just definitional).

Run: PYTHONIOENCODING=utf-8 python -m spike.over_ram_ceiling [ceiling_gb]
"""
import ctypes
import ctypes.wintypes as w
import os
import subprocess
import sys
import time

CLI = "C:/Users/kandr/lc/build/bin/llama-cli.exe"
MODEL = "e:/RAM Crusher/models/qwen2.5-3b-instruct-q4_k_m.gguf"
PROMPT = "C:/Users/kandr/niah_long.txt"
NCTX = 32768
NGEN = 32          # enough decode steps for a stable interactive t/s under the ceiling
RCKV = "C:/Users/kandr/rckv"

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
JobObjectExtendedLimitInformation = 9
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
ULONG_PTR = ctypes.c_size_t


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in
                ("r", "wc", "o", "rt", "wt", "ot")]


class BASIC(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", w.DWORD), ("MinWS", ctypes.c_size_t), ("MaxWS", ctypes.c_size_t),
                ("ActiveProcessLimit", w.DWORD), ("Affinity", ULONG_PTR),
                ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]


class EXT(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


k32.CreateJobObjectW.restype = w.HANDLE
k32.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]


def make_job(limit):
    job = k32.CreateJobObjectW(None, None)
    info = EXT()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = int(limit)
    ok = k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                     ctypes.byref(info), ctypes.sizeof(info))
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return job


def run_under_ceiling(label, extra_env, ceiling):
    for f in os.listdir(RCKV) if os.path.isdir(RCKV) else []:
        if f.startswith("rckv_"):
            try: os.remove(os.path.join(RCKV, f))
            except Exception: pass
    env = dict(os.environ, **extra_env)
    args = [CLI, "-m", MODEL, "-f", PROMPT, "-c", str(NCTX), "-st", "--no-display-prompt",
            "--temp", "0", "-n", str(NGEN), "-t", "4", "-fa", "off"]
    job = make_job(ceiling)
    proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    # assign to the memory-limited job immediately (before the KV buffer is committed)
    k32.AssignProcessToJobObject(job, int(proc._handle))
    out = proc.communicate(timeout=900)[0]
    code = proc.returncode
    needle = "91473" in (out or "")
    import re
    # a memory-denied llama.cpp typically aborts / prints alloc failure
    failed = (code != 0) or (not needle) or bool(
        re.search(r"alloc|out of memory|failed to|bad_alloc|std::bad", out or "", re.I))
    g = re.search(r"Generation:\s*([\d.]+)\s*t/s", out or "")
    tokps = float(g.group(1)) if g else float("nan")
    return dict(label=label, code=code, needle=needle, failed=failed, tokps=tokps, out=(out or "")[-400:])


def main():
    ceiling = float(sys.argv[1]) if len(sys.argv) > 1 else 3.4
    cb = int(ceiling * 1e9)
    print(f"=== RAM COMMIT CEILING = {ceiling:.1f} GB (between disk-backed 2.76 and dense 3.95) ===\n")
    dense = run_under_ceiling("DENSE (committed KV)", {}, cb)
    disk = run_under_ceiling("DISK-BACKED KV (file-mapped) + sparse+evict",
                             {"RC_KV_DISK": RCKV, "RC_KV_TOPK": "1", "RC_KV_KFRAC": "0.10",
                              "RC_KV_MAINTAIN": "1", "RC_KV_EVICT": "1",
                              "RC_KV_PAGE": os.getenv("RC_PAGE", "32")}, cb)
    for r in (dense, disk):
        verdict = "OOM/FAILED" if r["failed"] else "SURVIVED + needle"
        tps = "" if r["tokps"] != r["tokps"] else f" decode={r['tokps']:.1f} t/s"
        print(f"  {r['label']:<48} exit={r['code']:<6} needle={str(r['needle']):<6} -> {verdict}{tps}")
    print()
    if dense["failed"] and not disk["failed"]:
        print(f"  RESULT: under a real RAM ceiling, DENSE OOMs and DISK-BACKED serves the needle at")
        print(f"  {disk['tokps']:.1f} t/s (SIMD kernel; prior scalar baseline was ~2.6 t/s). This is the")
        print("  interactive-at->RAM capacity win on a REAL model, demonstrated (not definitional).")
    else:
        print("  RESULT: contrast NOT clean on this box (Windows Job-Object/file-mapping accounting).")
        print(f"    dense.failed={dense['failed']} disk.failed={disk['failed']} — honest negative; the")
        print("    clean version needs Linux (madvise/cgroup) or a swap=0 host. Commit-gap still holds.")
        print(f"    dense tail: {dense['out'][-200:]}")


if __name__ == "__main__":
    main()
