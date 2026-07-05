import numpy as np
from ramcrusher.kvpages import PagedKV


def _kv(n, d, needle_pos, seed=0):
    rng = np.random.default_rng(seed)
    K = rng.standard_normal((n, d)) * 0.3
    V = rng.standard_normal((n, d))
    q = rng.standard_normal(d)
    K[needle_pos] = q * 3.0                 # a key strongly aligned with the query (the "needle")
    V[needle_pos] = np.ones(d) * 5.0        # distinctive value
    return K, V, q


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_topk_selects_the_needle_page():
    K, V, q = _kv(512, 16, needle_pos=300)
    kv = PagedKV(K, V, page_size=64)
    assert 300 // 64 in kv.topk_pages(q, k=2)         # query-aware selection finds the needle's page


def test_topk_attention_matches_full_at_a_fraction_of_tokens():
    K, V, q = _kv(512, 16, needle_pos=300)
    kv = PagedKV(K, V, page_size=64)
    full = kv.attend_full(q)
    approx = kv.attend(q, k=2)                          # 2 of 8 pages -> 128 of 512 tokens
    assert _cos(full, approx) > 0.99                    # dominant (needle) contribution preserved
    assert kv.tokens_touched(k=2) == 128 < kv.n         # 4x fewer tokens moved


def test_missing_the_needle_page_loses_the_answer():
    K, V, q = _kv(512, 16, needle_pos=300)
    kv = PagedKV(K, V, page_size=64)
    full = kv.attend_full(q)
    bad = [p for p in range(kv.npages) if p != 300 // 64][:2]   # pages WITHOUT the needle
    assert _cos(full, kv.attend_pages(q, bad)) < 0.9    # wrong pages -> wrong output


def test_criticality_length_matches_pages():
    K, V, q = _kv(300, 8, needle_pos=100, seed=1)
    kv = PagedKV(K, V, page_size=64)
    assert len(kv.criticality(q)) == kv.npages == 5     # 300/64 -> 5 pages (last partial)
