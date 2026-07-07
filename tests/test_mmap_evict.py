"""Cold-page eviction primitive for the disk-backed KV (spike/mmap_evict_rss, Item 1).

Locks the deterministic property (evicted file-mapping pages reload intact from the
file) and, when psutil is available, a soft RSS-drop check. RSS magnitudes are
environment-dependent, so the hard assertions are on data integrity + OS acceptance."""
import mmap
import os
import tempfile

from spike.mmap_evict_rss import evict, PAGE


def test_eviction_preserves_file_backed_data():
    npages = 4096                                  # 16 MiB mapping
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "kv.bin")
        with open(path, "wb") as f:
            f.truncate(npages * PAGE)
        fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
        mm = mmap.mmap(fd, npages * PAGE)
        try:
            for pi in range(npages):               # marker per page
                mm[pi * PAGE] = (pi * 7) & 0xFF
            mm.flush()

            cold = [pi for pi in range(npages) if pi % 4 != 0]   # evict 75%
            accepted = evict(mm, cold)
            assert accepted == len(cold)           # OS accepted every eviction

            # evicted pages fault back in FROM THE FILE with identical content
            for pi in cold:
                assert mm[pi * PAGE] == (pi * 7) & 0xFF
        finally:
            mm.close(); os.close(fd)


def test_eviction_releases_working_set_when_measurable():
    import pytest
    ps = pytest.importorskip("psutil")            # skip cleanly if RSS can't be measured
    proc = ps.Process()
    npages = 32768                                 # 128 MiB — large enough to clear RSS noise
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "kv.bin")
        with open(path, "wb") as f:
            f.truncate(npages * PAGE)
        fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
        mm = mmap.mmap(fd, npages * PAGE)
        try:
            for pi in range(npages):
                mm[pi * PAGE] = pi & 0xFF
            mm.flush()
            touched = proc.memory_info().rss
            evict(mm, [pi for pi in range(npages) if pi % 10 != 0])   # evict 90%
            released = touched - proc.memory_info().rss
            # released most of the 128 MiB (allow slack for measurement noise/OS timing)
            assert released > 32 * 1024 * 1024, f"only released {released/1e6:.0f} MB"
        finally:
            mm.close(); os.close(fd)
