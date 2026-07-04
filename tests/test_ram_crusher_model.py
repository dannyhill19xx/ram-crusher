import math
import pytest
from calc.ram_crusher_model import ModelProfile, kv_cache_bytes


def test_kv_cache_bytes_classic_attention():
    # 32 layers, 8 KV heads (GQA), head_dim 128, fp16 (2 bytes)
    m = ModelProfile(name="t", n_layers=32, n_kv_heads=8, head_dim=128,
                     dtype_bytes=2.0, weight_bytes=14e9)
    # 2 * 32 * 8 * 128 * N * 2  == 131072 * N
    assert kv_cache_bytes(m, n_tokens=1) == pytest.approx(131072)
    assert kv_cache_bytes(m, n_tokens=1_000_000) == pytest.approx(131072 * 1_000_000)


def test_kv_cache_scales_with_batch():
    m = ModelProfile(name="t", n_layers=1, n_kv_heads=1, head_dim=1,
                     dtype_bytes=1.0, weight_bytes=1.0)
    assert kv_cache_bytes(m, n_tokens=10, batch=4) == pytest.approx(2 * 10 * 4)


def test_streaming_state_model_does_not_grow_with_n():
    # SSM/RWKV: constant state, no KV growth
    m = ModelProfile(name="ssm", n_layers=24, n_kv_heads=0, head_dim=0,
                     dtype_bytes=2.0, weight_bytes=3e9, kv_state_bytes=8e6)
    assert kv_cache_bytes(m, n_tokens=1_000) == kv_cache_bytes(m, n_tokens=10_000_000)
    assert kv_cache_bytes(m, n_tokens=5_000) == pytest.approx(8e6)


def test_active_weight_bytes_defaults_to_weight_bytes():
    m = ModelProfile(name="dense", n_layers=1, n_kv_heads=1, head_dim=1,
                     dtype_bytes=1.0, weight_bytes=42.0)
    assert m.active_weight_bytes == 42.0
