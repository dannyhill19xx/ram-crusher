"""Tests for the NVMe KV-offload path (ramcrusher/kv_offload.py): correctness of
attention over disk-paged selected pages, and the systems invariants (bytes read
from store scale with k, RAM resident scales with bounds+hot, not context)."""
import numpy as np
import pytest

from ramcrusher.kv_offload import OffloadedPagedKV


def _planted(n=512, d=32, page=32, needle_at=300, seed=0):
    rng = np.random.default_rng(seed)
    K = (rng.standard_normal((n, d)) * 0.3).astype(np.float32)
    V = rng.standard_normal((n, d)).astype(np.float32)
    q = rng.standard_normal(d).astype(np.float32)
    K[needle_at] = q * 3.0            # one clearly-dominant key
    V[needle_at] = np.ones(d, np.float32) * 5.0
    return K, V, q


def _full_attention(K, V, q):
    s = K @ q; s -= s.max(); w = np.exp(s); w /= w.sum()
    return w @ V


def test_selected_matches_full_on_dominant_needle(tmp_path):
    K, V, q = _planted()
    kv = OffloadedPagedKV(K, V, page_size=32, store_root=str(tmp_path), sink_pages=1, recent_pages=1)
    got = kv.attend(q, k=3)
    ref = _full_attention(K, V, q)
    # the needle page dominates the softmax mass -> top-k output ~= full attention
    assert np.allclose(got, ref, atol=1e-2)


def test_reference_equals_numpy_full(tmp_path):
    K, V, q = _planted(seed=1)
    kv = OffloadedPagedKV(K, V, page_size=32, store_root=str(tmp_path))
    assert np.allclose(kv.attend_full_reference(q), _full_attention(K, V, q), atol=1e-4)


def test_store_bytes_scale_with_k_not_context(tmp_path):
    K, V, q = _planted(n=1024, d=32, page=32, needle_at=700)
    kv = OffloadedPagedKV(K, V, page_size=32, store_root=str(tmp_path), sink_pages=1, recent_pages=2)
    kv.reset_counters()
    kv.attend(q, k=4)
    # bytes read from NVMe this step must be far below the full KV size
    assert kv.bytes_loaded > 0
    assert kv.bytes_loaded < 0.4 * kv.full_kv_bytes()


def test_ram_resident_below_full_kv(tmp_path):
    K, V, q = _planted(n=2048, d=64, page=64, needle_at=1500)
    kv = OffloadedPagedKV(K, V, page_size=64, store_root=str(tmp_path), sink_pages=1, recent_pages=2)
    # resident = per-page bounds + hot (sink+recent) pages, independent of most of the context
    assert kv.ram_resident_bytes() < kv.full_kv_bytes()


def test_prefetch_matches_serial(tmp_path):
    K, V, q = _planted(n=1024, d=32, needle_at=800, seed=2)
    kv = OffloadedPagedKV(K, V, page_size=32, store_root=str(tmp_path))
    serial = kv.attend(q, k=5, prefetch=False)
    parallel = kv.attend(q, k=5, prefetch=True)
    assert np.allclose(serial, parallel, atol=1e-5)


def test_hot_pages_are_zero_store_reads(tmp_path):
    K, V, q = _planted(n=512, d=32, needle_at=20)   # needle in sink page 0
    kv = OffloadedPagedKV(K, V, page_size=32, store_root=str(tmp_path), sink_pages=1, recent_pages=1)
    kv.reset_counters()
    # attend over ONLY the hot (sink+recent) pages -> must read ZERO bytes from the store
    kv._attend_over(q, sorted(kv.hot), prefetch=False, count=True)
    assert kv.bytes_loaded == 0
    assert kv.loads == 0


def test_store_read_equals_selected_cold_page_bytes(tmp_path):
    # pin the exact accounting: bytes_loaded == sum of selected COLD pages' K+V bytes, no double-count
    K, V, q = _planted(n=1024, d=32, page=32, needle_at=700)
    kv = OffloadedPagedKV(K, V, page_size=32, store_root=str(tmp_path), sink_pages=1, recent_pages=2)
    pages = kv.select(q, k=4)
    cold = [p for p in pages if p not in kv.hot]
    expected = sum((min((p + 1) * 32, 1024) - p * 32) * 32 * 4 * 2 for p in cold)
    kv.reset_counters()
    kv._attend_over(q, pages, prefetch=False, count=True)
    assert kv.bytes_loaded == expected
    # prefetch path must count the SAME (no double-count)
    kv.reset_counters()
    kv._attend_over(q, pages, prefetch=True, count=True)
    assert kv.bytes_loaded == expected


def test_prefetch_surfaces_load_error_no_deadlock(tmp_path):
    import os
    K, V, q = _planted(n=1024, d=32, needle_at=800, seed=9)
    kv = OffloadedPagedKV(K, V, page_size=32, store_root=str(tmp_path))
    # corrupt the store: delete a cold shard that will be selected
    pages = [p for p in kv.select(q, k=6) if p not in kv.hot]
    os.remove(os.path.join(str(tmp_path), f"p{pages[0]}.shard"))
    # prefetch must raise (not hang) — the producer-exception path enqueues the sentinel
    with pytest.raises(Exception):
        kv.attend(q, k=6, prefetch=True)
