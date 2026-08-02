"""Tests for the GenerationalKVCollector (ramcrusher/gc_collector.py): the
never-swap budget invariant, reversible eviction<->recall, liveness accrual,
attention correctness through collection, and pin protection."""
import numpy as np
import pytest

from ramcrusher.gc_collector import GenerationalKVCollector


def _full_attention(K, V, q):
    s = K @ q; s -= s.max(); w = np.exp(s); w /= w.sum()
    return w @ V


def _mk(tmp_path, n_pages=10, page=16, d=16, budget=6, seed=0, young=2, sink=1):
    rng = np.random.default_rng(seed)
    K = (rng.standard_normal((n_pages * page, d)) * 0.3).astype(np.float32)
    V = rng.standard_normal((n_pages * page, d)).astype(np.float32)
    gc = GenerationalKVCollector(d=d, page_size=page, ram_budget_pages=budget,
                                 store_root=str(tmp_path), young_pages=young, sink_pages=sink)
    gc.append_tokens(K, V)
    return gc, K, V, page


def test_never_swap_budget_invariant(tmp_path):
    gc, K, V, page = _mk(tmp_path, n_pages=12, budget=6)
    assert gc.resident_pages() <= 6                      # enforced during append
    rng = np.random.default_rng(1)
    for _ in range(30):
        gc.observe(rng.standard_normal(gc.d).astype(np.float32), k=3)
        assert gc.resident_pages() <= 6                  # never exceeds budget (never swaps)


def test_eviction_then_recall_is_reversible(tmp_path):
    # plant a strongly-dominant needle in an early (evictable) page; a query in its
    # direction must recall it from disk and reproduce full attention.
    d, page = 16, 16
    rng = np.random.default_rng(2)
    K = (rng.standard_normal((12 * page, d)) * 0.3).astype(np.float32)
    V = rng.standard_normal((12 * page, d)).astype(np.float32)
    K[3 * page + 1] = np.ones(d, np.float32) * 3.0       # dominant key in page 3
    V[3 * page + 1] = np.ones(d, np.float32) * 5.0
    q = np.ones(d, np.float32) * 3.0                     # score ~ 9d, dwarfs the rest
    gc = GenerationalKVCollector(d=d, page_size=page, ram_budget_pages=5,
                                 store_root=str(tmp_path / "r"), young_pages=2, sink_pages=1)
    gc.append_tokens(K, V)
    for _ in range(10):                                  # cold random queries churn residency
        gc.observe(rng.standard_normal(d).astype(np.float32), k=2)
    if 3 in gc._res:                                     # deterministically send page 3 to disk
        gc._evict(3)
    assert 3 in gc._on_disk
    r0 = gc.stats["recalls"]
    out = gc.observe(q, k=2)                              # needle query -> must recall page 3
    ref = _full_attention(K, V, q)
    assert gc.stats["recalls"] > r0                       # page 3 was recalled from disk
    assert 3 in gc._res
    assert np.allclose(out, ref, atol=1e-2)               # reproduces full attention after recall


def test_liveness_accrues_for_attended_pages(tmp_path):
    d, page = 16, 16
    rng = np.random.default_rng(5)
    K = (rng.standard_normal((10 * page, d)) * 0.3).astype(np.float32)
    V = rng.standard_normal((10 * page, d)).astype(np.float32)
    K[2 * page] = np.ones(d, np.float32) * 3.0           # dominant key in page 2
    gc = GenerationalKVCollector(d=d, page_size=page, ram_budget_pages=10,   # no eviction
                                 store_root=str(tmp_path), young_pages=2, sink_pages=1)
    gc.append_tokens(K, V)
    q = np.ones(d, np.float32) * 3.0
    for _ in range(5):
        gc.observe(q, k=1)
    assert gc.liveness[2] > 0.0
    assert gc.liveness[2] > gc.liveness[7]               # a never-hot page stays ~0


def test_pinned_page_never_evicted(tmp_path):
    gc, K, V, page = _mk(tmp_path, n_pages=12, budget=5, young=1, sink=1)
    gc.pinned.add(4)                                        # pin a middle page
    rng = np.random.default_rng(3)
    for _ in range(40):
        gc.observe(rng.standard_normal(gc.d).astype(np.float32), k=2)
    assert 4 in gc._res                                     # pinned stays resident
    assert 4 not in gc._on_disk


def test_collection_accounting_and_final_state(tmp_path):
    gc, K, V, page = _mk(tmp_path, n_pages=16, budget=6)
    rng = np.random.default_rng(4)
    for _ in range(50):
        gc.observe(rng.standard_normal(gc.d).astype(np.float32), k=2)
    st = gc.finalize_stats()
    assert st["evictions"] >= 1
    assert st["died_at_end"] == len(gc._on_disk)          # cold-at-end = pages on disk
    assert st["resident_at_end"] == gc.resident_pages()
    assert st["died_at_end"] + st["resident_at_end"] == gc.npages   # every page is one or the other


def test_budget_below_protected_set_is_rejected(tmp_path):
    with pytest.raises(AssertionError):                   # budget must fit sink+young
        GenerationalKVCollector(d=8, page_size=8, ram_budget_pages=2,
                                store_root=str(tmp_path), young_pages=2, sink_pages=1)


def test_budget_below_working_set_raises_informative_error(tmp_path):
    # sink+young = 3 (constructor OK), but observe with k=3 needs W = 6 pages resident.
    # Before this guard the failure was a bare `assert len(_res) <= self.budget` from
    # deep inside observe(); now the caller learns which knob to move (WASTE #11).
    gc, K, V, page = _mk(tmp_path, n_pages=12, budget=5, young=2, sink=1)     # 5 < W=6
    q = np.zeros(gc.d, np.float32)
    with pytest.raises(ValueError, match="working set"):
        gc.observe(q, k=3)
    # sanity: with k small enough to fit the budget, observe still works
    gc.observe(q, k=1)                                                        # W = 4 <= 5


def test_correctness_no_budget_pressure_matches_full(tmp_path):
    # with a generous budget and k covering the needle, output tracks full attention
    gc, K, V, page = _mk(tmp_path, n_pages=8, budget=8, seed=7)
    needle = 5 * page + 3
    K[needle] = np.ones(gc.d, np.float32)                   # dominant key
    V[needle] = np.arange(gc.d, dtype=np.float32)
    gc2 = GenerationalKVCollector(d=gc.d, page_size=page, ram_budget_pages=8,
                                  store_root=str(tmp_path / "c"), young_pages=2, sink_pages=1)
    gc2.append_tokens(K, V)
    q = np.ones(gc.d, np.float32)
    out = gc2.observe(q, k=3)
    assert np.allclose(out, _full_attention(K, V, q), atol=1e-2)
