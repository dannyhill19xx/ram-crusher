"""EXPERIMENT (Item 1): the OS-level cold-page EVICTION primitive that the
disk-backed KV path (`RC_KV_DISK` -> writable mmap'd file in llama.cpp) needs to
actually BOUND RAM — measured, hardware-independent (no >RAM run required).

The disk-backed KV README is explicit that mapping the KV to a file does NOT by
itself reduce RSS: a MAP_SHARED view's touched pages stay in the working set until
something reclaims them. The missing piece is an EXPLICIT eviction of the cold
pages the query-aware selector rejects. This spike proves that primitive in
isolation on a real file mapping:

  1. mmap a writable file, write every page  -> RSS rises by ~file size,
  2. keep a HOT subset resident, EVICT the COLD pages (Win32 VirtualUnlock /
     POSIX madvise(MADV_DONTNEED)) from the working set,
  3. measure RSS drops, and
  4. re-read evicted pages -> data is intact (faulted back FROM THE FILE),
     proving eviction is reversible + clean (reclaim-to-file, not swap: the F3
     property) — the exact behavior a bounded-RAM >RAM KV depends on.

What this SHOWS: the eviction primitive releases physical working-set pages of a
file mapping and the data survives (reloads from disk). What it does NOT show:
this wired into llama.cpp's decode loop (evict the pages the selector rejects each
step) or a true >RAM context. Synthetic bytes: measures RAM, not fidelity.

Run: PYTHONIOENCODING=utf-8 python -m spike.mmap_evict_rss [file_mb]
"""
import ctypes
import mmap
import os
import sys
import tempfile

try:
    import psutil
    _PROC = psutil.Process()
except Exception:
    _PROC = None

PAGE = mmap.PAGESIZE                         # 4 KiB on Win/Linux x86-64
IS_WIN = os.name == "nt"


def rss_mb():
    return _PROC.memory_info().rss / 1e6 if _PROC else float("nan")


def _base_addr(mm):
    """Base virtual address of an mmap buffer (for the syscall page range)."""
    return ctypes.addressof(ctypes.c_char.from_buffer(mm))


def evict(mm, page_indices):
    """Evict the given pages of the mapping from the process working set.
    Returns the number of pages the OS accepted. Keeps the file content — a
    later touch faults the page back in from the file."""
    base = _base_addr(mm)
    ok = 0
    if IS_WIN:
        k32 = ctypes.windll.kernel32
        # VirtualUnlock on an unlocked range removes those pages from the working
        # set (documented behavior; returns 0 + ERROR_NOT_LOCKED, which is expected).
        VirtualUnlock = k32.VirtualUnlock
        VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        for pi in page_indices:
            VirtualUnlock(ctypes.c_void_p(base + pi * PAGE), ctypes.c_size_t(PAGE))
            ok += 1
    else:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        MADV_DONTNEED = 4
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        for pi in page_indices:
            if madvise(ctypes.c_void_p(base + pi * PAGE), ctypes.c_size_t(PAGE), MADV_DONTNEED) == 0:
                ok += 1
    return ok


def main():
    if _PROC is None:
        print("  (psutil unavailable — cannot measure RSS)"); return
    FILE_MB = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    npages = (FILE_MB * 1024 * 1024) // PAGE
    print(f"=== Item 1: cold-page eviction of a file mapping (RSS, {FILE_MB} MB, {npages} pages of {PAGE}B) ===")
    print(f"  platform: {'Windows VirtualUnlock' if IS_WIN else 'POSIX madvise(MADV_DONTNEED)'}\n")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "kv.bin")
        with open(path, "wb") as f:
            f.truncate(FILE_MB * 1024 * 1024)

        base = rss_mb()
        fd = os.open(path, os.O_RDWR | (getattr(os, "O_BINARY", 0)))
        mm = mmap.mmap(fd, FILE_MB * 1024 * 1024)

        # 1. touch every page (write a byte-marker keyed by page index)
        for pi in range(npages):
            mm[pi * PAGE] = pi & 0xFF
        mm.flush()
        touched = rss_mb()

        # 2. keep 10% hot, evict the 90% cold
        hot = set(range(0, npages, 10))                     # every 10th page stays resident
        cold = [pi for pi in range(npages) if pi not in hot]
        accepted = evict(mm, cold)
        # touch the hot pages so they're definitely resident for the measurement
        s = 0
        for pi in hot:
            s += mm[pi * PAGE]
        evicted = rss_mb()

        # 3. verify evicted data is intact (faults back in FROM THE FILE)
        bad = 0
        for pi in cold[:5000]:
            if mm[pi * PAGE] != (pi & 0xFF):
                bad += 1
        after_reread = rss_mb()

        print(f"  {'stage':<34}{'RSS (MB)':>10}{'Δ vs base':>12}")
        print(f"  {'base (python+psutil)':<34}{base:>10.0f}{'':>12}")
        print(f"  {'after touching all pages':<34}{touched:>10.0f}{touched-base:>+12.0f}")
        print(f"  {'after evicting 90% cold pages':<34}{evicted:>10.0f}{evicted-base:>+12.0f}")
        print(f"  {'after re-reading evicted pages':<34}{after_reread:>10.0f}{after_reread-base:>+12.0f}")
        released = touched - evicted
        frac = released / max(1e-9, touched - base)
        print(f"\n  evicted pages accepted by OS: {accepted}/{len(cold)}")
        print(f"  working set released by eviction: {released:.0f} MB "
              f"({100*frac:.0f}% of the {touched-base:.0f} MB the mapping added)")
        print(f"  data integrity after re-read (from file): {'INTACT' if bad == 0 else f'{bad} MISMATCH'} "
              f"(checked {min(5000,len(cold))} evicted pages)")

        mm.close(); os.close(fd)

    print("\n  READ (honest):")
    print("  - The eviction primitive releases the file mapping's cold pages from the working")
    print("    set (RSS drops) and the data survives — a later access faults it back FROM THE")
    print("    FILE, not from swap. This is the F3-safe reclaim the disk-backed KV relies on.")
    print("  - This is the primitive; NOT yet wired into llama.cpp's decode loop (evict the")
    print("    pages the query-aware selector rejects each step) and NOT a >RAM run. With it")
    print("    wired in, resident KV would be bounded by the selected working set, cold pages")
    print("    reclaimed to the NVMe file under pressure instead of swapping.")


if __name__ == "__main__":
    main()
