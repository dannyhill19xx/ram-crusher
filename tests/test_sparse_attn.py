"""Fast, model-free tests for the real-model sparse-KV attention plumbing
(ramcrusher/sparse_attn.py). The full real-model experiment lives in
spike/real_model_sparse_kv.py; here we lock the invariants that must hold for
that experiment to be trustworthy:

  1. the native kernel matches the validated PagedKV reference (parity),
  2. page selection respects mode / sink / recent,
  3. the attention interception returns the EXACT shape HF expects, and
  4. 'dense' mode is a true passthrough (identical to unpatched attention).

Skips cleanly if the native DLL is absent.
"""
import os

import numpy as np
import pytest

from ramcrusher.kvpages import PagedKV
from ramcrusher.sparse_attn import NativeKV, SparseConfig, install, _select_pages

_HAVE_DLL = NativeKV.available()
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not _HAVE_DLL, reason="native/ramcrusher_kv.dll not built")


def _rand_kv(n=200, d=64, seed=0):
    rng = np.random.default_rng(seed)
    K = (rng.standard_normal((n, d)) * 0.3).astype(np.float32)
    V = rng.standard_normal((n, d)).astype(np.float32)
    q = rng.standard_normal(d).astype(np.float32)
    return K, V, q


def test_native_matches_python_reference():
    K, V, q = _rand_kv()
    kv, py = NativeKV(K, V, 32), PagedKV(K, V, 32)
    try:
        assert kv.topk_pages(q, 4) == py.topk_pages(q, 4)
        pages = py.topk_pages(q, 4)
        assert np.allclose(kv.attend_pages(q, pages), py.attend_pages(q, pages), atol=1e-2)
        assert np.allclose(kv.attend_topk(q, 4), py.attend(q, 4), atol=1e-2)
        assert np.allclose(kv.attend_full(q), py.attend_full(q), atol=1e-2)
    finally:
        kv.free()


def test_select_pages_modes():
    K, V, q = _rand_kv(n=320)          # 320/32 = 10 pages
    py = PagedKV(K, V, 32)
    n_pages = py.npages
    # topk with sink: always keeps page 0
    cfg = SparseConfig(page_size=32, k_frac=0.3, mode="topk", include_sink=True, recent_pages=2)
    pages = _select_pages(None, q, cfg, n_pages, use_python=True, py=py)
    assert 0 in pages                                   # sink
    assert (n_pages - 1) in pages and (n_pages - 2) in pages  # recent window
    assert pages == sorted(set(pages))                  # sorted, deduped
    # recent mode: contiguous tail of length k
    cfg_r = SparseConfig(page_size=32, k_frac=0.3, mode="recent")
    k = cfg_r.k_for(n_pages)
    assert _select_pages(None, q, cfg_r, n_pages, True, py) == list(range(n_pages - k, n_pages))


def _fake_module(layer_idx=0, groups=7):
    import types
    # `training` is read by HF's original eager path (dropout) on delegation.
    return types.SimpleNamespace(layer_idx=layer_idx, num_key_value_groups=groups, training=False)


def test_interception_shape_contract():
    # decode step: q_len==1, GQA 14 Q-heads over 2 KV-heads, head_dim 64.
    # 320 tokens / page 32 = 10 pages > k(=4) so the sparse path actually fires.
    q = torch.randn(1, 14, 1, 64)
    k = torch.randn(1, 2, 320, 64)
    v = torch.randn(1, 2, 320, 64)
    cfg = SparseConfig(page_size=32, k_frac=0.25, mode="topk", include_sink=True, recent_pages=2)
    h = install(cfg)
    import transformers.models.qwen2.modeling_qwen2 as m
    try:
        out, w = m.eager_attention_forward(_fake_module(), q, k, v, None, 0.125)
        assert out.shape == (1, 1, 14, 64)   # (B, q_len, num_heads, head_dim) — HF reshapes this
        assert w is None
        assert torch.isfinite(out).all()
        assert h.stats.kernel_used and h.stats.head_calls == 14
    finally:
        h.uninstall()


def test_dense_mode_is_passthrough():
    q = torch.randn(1, 14, 1, 64)
    k = torch.randn(1, 2, 90, 64)
    v = torch.randn(1, 2, 90, 64)
    import transformers.models.qwen2.modeling_qwen2 as m
    orig = m.eager_attention_forward
    ref, _ = orig(_fake_module(), q, k, v, None, 0.125)
    h = install(SparseConfig(mode="dense"))
    try:
        out, _ = m.eager_attention_forward(_fake_module(), q, k, v, None, 0.125)
        assert torch.allclose(out, ref, atol=1e-6)   # dense mode must equal unpatched attention
    finally:
        h.uninstall()


def test_prefill_delegates_to_dense():
    # q_len>1 (prefill) must NOT be sparsified — delegate to the original path.
    q = torch.randn(1, 14, 5, 64)
    k = torch.randn(1, 2, 5, 64)
    v = torch.randn(1, 2, 5, 64)
    import transformers.models.qwen2.modeling_qwen2 as m
    orig = m.eager_attention_forward
    ref, _ = orig(_fake_module(), q, k, v, None, 0.125)
    h = install(SparseConfig(page_size=32, mode="topk"))
    try:
        out, _ = m.eager_attention_forward(_fake_module(), q, k, v, None, 0.125)
        assert out.shape == (1, 5, 14, 64)
        assert torch.allclose(out, ref, atol=1e-6)   # prefill unaffected by sparsity
        assert h.stats.head_calls == 0               # kernel not invoked during prefill
    finally:
        h.uninstall()
