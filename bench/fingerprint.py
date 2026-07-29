"""Machine + toolchain fingerprint.

The project's own standing lesson (README, PROGRESS.md) is that the *shapes* of the
measurements generalize but the *constants are per-machine*. So a benchmark number is
meaningless without the box and the build it came from — in particular the SIMD flags:
a generic AVX2 llama-cpp-python wheel and a native AVX-512 build differ by more than
most code changes ever will, and comparing across them silently attributes a toolchain
win to a code change. `compare` refuses to treat differing fingerprints as comparable.
"""
import os
import platform
import subprocess
import sys

_SIMD_KEYS = ("AVX", "AVX2", "AVX512", "AVX512_VBMI", "AVX512_VNNI", "AVX512_BF16",
              "AMX_INT8", "FMA", "F16C", "NEON", "SVE", "LLAMAFILE", "REPACK", "OPENMP")


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=15)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _git_dirty():
    try:
        out = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                             text=True, timeout=15)
        return bool(out.stdout.strip())
    except Exception:
        return False


def cpu_count_physical():
    """Physical cores, not SMT siblings. Decode is memory-bound: the project measured
    (spike/threads.py) that throughput plateaus at physical cores and COLLAPSES on
    oversubscription, so thread defaults must key off this, not os.cpu_count()."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores"
                 " -Sum).Sum"],
                capture_output=True, text=True, timeout=30)
            return int(out.stdout.strip())
        except Exception:
            pass
    return max(1, (os.cpu_count() or 2) // 2)


def total_ram_bytes():
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                capture_output=True, text=True, timeout=30)
            return int(out.stdout.strip())
        except Exception:
            return 0
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except Exception:
        return 0


def cpu_flags():
    """What the SILICON can do, via CPUID — independent of what the build uses.

    This exists because of a real, costly miss found on 2026-07-29: the dev box is a
    Tiger Lake i7-1165G7 with AVX512F/VNNI/VBMI, while the installed llama-cpp-python
    wheel reports AVX2 only. The optimization plan (docs/optimization/2026-07-08) had
    therefore filed "native AVX-512 rebuild" as a *client-VM* action, and every local
    measurement was taken on a build ignoring the widest units the CPU has. Recording
    capability separately from usage makes that class of miss impossible to keep.
    """
    try:
        import cpuinfo
    except Exception:
        return {}
    try:
        flags = set(cpuinfo.get_cpu_info().get("flags") or [])
    except Exception:
        return {}
    return {f: True for f in sorted(flags)
            if f.startswith(("avx", "amx", "sse4", "sve")) or f in ("f16c", "fma", "bmi2")}


# CPUID flag -> the llama.cpp system_info key that would prove the build uses it.
_CAPABILITY_MAP = {
    "avx512f": "AVX512",
    "avx512vnni": "AVX512_VNNI",
    "avx512vbmi": "AVX512_VBMI",
    "avx512_bf16": "AVX512_BF16",
    "amx_int8": "AMX_INT8",
}


def unused_capabilities(fp):
    """SIMD features the CPU HAS but the loaded inference build does NOT use.

    Returns [(cpuid_flag, llama_flag)]. Empty when there is nothing on the table, when
    py-cpuinfo is absent, or when no inference runtime is loaded — absence of evidence is
    reported as nothing to claim, never as "fully optimized".
    """
    have, uses = fp.get("cpu_flags") or {}, fp.get("simd") or {}
    if not have or not uses:
        return []
    return [(cf, lf) for cf, lf in _CAPABILITY_MAP.items()
            if have.get(cf) and not uses.get(lf)]


def llama_simd_flags():
    """Parse llama.cpp's own system_info into {flag: bool}. Returns {} if the runtime is
    absent — a retrieval-only benchmark run must not require a 5 GB inference stack."""
    try:
        import llama_cpp
        raw = llama_cpp.llama_print_system_info()
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    except Exception:
        return {}
    flags = {}
    for part in text.split("|"):
        if "=" not in part:
            continue
        key, _, val = part.partition("=")
        key, val = key.strip(), val.strip()
        if key in _SIMD_KEYS:
            flags[key] = val == "1"
    return flags


def package_versions(names=("llama_cpp", "numpy", "fastembed", "flashrank", "torch",
                           "transformers", "snowballstemmer")):
    out = {}
    for name in names:
        try:
            mod = __import__(name)
            out[name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            out[name] = None          # explicitly absent, distinct from "unknown version"
    return out


def collect(with_runtime=True):
    """Full fingerprint dict. `with_runtime=False` skips importing the inference stack."""
    fp = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cores_physical": cpu_count_physical(),
        "cores_logical": os.cpu_count() or 0,
        "ram_bytes": total_ram_bytes(),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
    }
    fp["cpu_flags"] = cpu_flags()               # capability (CPUID), cheap, no runtime needed
    if with_runtime:
        fp["simd"] = llama_simd_flags()         # usage (what the build actually compiled in)
        fp["packages"] = package_versions()
    return fp


def comparable_key(fp):
    """The subset that MUST match for two runs to be comparable at all.

    Deliberately excludes git_commit (the whole point is comparing commits) and package
    versions (a dependency bump is a legitimate thing to measure) — but includes SIMD
    flags and core count, because those change the physics rather than the code.
    """
    simd = fp.get("simd") or {}
    return {
        "cpu": fp.get("cpu"),
        "cores_physical": fp.get("cores_physical"),
        "simd": {k: bool(v) for k, v in sorted(simd.items())},
    }
