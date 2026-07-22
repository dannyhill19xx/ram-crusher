import math
import pytest
from calc.ram_crusher_model import (ModelProfile, kv_cache_bytes, kv_growing_bytes_per_token,
                                     bytes_per_step, tokens_per_second, StepBytes,
                                     Tier, place_in_tiers, GiB)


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


def _hybrid_bonsai_like():
    # shape from prism-ml/Bonsai-27B-gguf GGUF metadata (general.architecture=qwen35):
    # 64 blocks total, 16 classic-attention (GQA 24q/4kv, head_dim 64), 48 Gated-DeltaNet
    # (fixed recurrent state, doesn't grow with n_tokens). kv_state_bytes is a stand-in
    # total for the 48 SSM layers' fixed per-sequence state.
    return ModelProfile(name="bonsai-27b-like", n_layers=64, n_attn_layers=16,
                        n_kv_heads=4, head_dim=64, dtype_bytes=2.0,
                        weight_bytes=6e9, kv_state_bytes=50e6)


def test_hybrid_kv_cache_bytes_is_fixed_ssm_plus_growing_attention():
    m = _hybrid_bonsai_like()
    # growing part uses n_attn_layers (16), NOT n_layers (64)
    growing_per_tok = 2 * 16 * 4 * 64 * 2.0
    assert kv_growing_bytes_per_token(m) == pytest.approx(growing_per_tok)
    assert kv_cache_bytes(m, n_tokens=1000) == pytest.approx(50e6 + growing_per_tok * 1000)
    # the fixed SSM state is present even at n_tokens=0-ish (constant floor)
    assert kv_cache_bytes(m, n_tokens=1) == pytest.approx(50e6 + growing_per_tok)


def test_hybrid_kv_cache_bytes_scales_only_the_attention_part_with_n_tokens():
    m = _hybrid_bonsai_like()
    small = kv_cache_bytes(m, n_tokens=1000)
    big = kv_cache_bytes(m, n_tokens=1_000_000)
    growing_per_tok = kv_growing_bytes_per_token(m)
    # the delta between two lengths is purely the growing term (fixed state cancels out)
    assert big - small == pytest.approx(growing_per_tok * (1_000_000 - 1000))


def test_n_attn_layers_defaults_to_n_layers_for_classic_dense_models():
    m = ModelProfile(name="dense", n_layers=32, n_kv_heads=8, head_dim=128,
                     dtype_bytes=2.0, weight_bytes=14e9)
    assert m.n_attn_layers == 32


def test_active_weight_bytes_defaults_to_weight_bytes():
    m = ModelProfile(name="dense", n_layers=1, n_kv_heads=1, head_dim=1,
                     dtype_bytes=1.0, weight_bytes=42.0)
    assert m.active_weight_bytes == 42.0


def _dense():
    # 70B-ish int4: weights 35e9 bytes; 80 layers, 8 kv heads, head_dim 128, int4 kv (0.5)
    return ModelProfile(name="70b-q4", n_layers=80, n_kv_heads=8, head_dim=128,
                        dtype_bytes=0.5, weight_bytes=35e9)


def test_bytes_per_step_serial_components():
    m = _dense()
    sb = bytes_per_step(m, n_tokens=100_000, batch=1, sparsity=1.0)
    assert isinstance(sb, StepBytes)
    assert sb.weight_bytes == pytest.approx(35e9)              # dense reads all weights
    # kv = 2*80*8*128*100000*0.5 = 8.192e9
    assert sb.kv_bytes == pytest.approx(2 * 80 * 8 * 128 * 100_000 * 0.5)
    assert sb.tokens == 1


def test_sparsity_reduces_kv_bytes():
    m = _dense()
    full = bytes_per_step(m, n_tokens=100_000, batch=1, sparsity=1.0).kv_bytes
    sparse = bytes_per_step(m, n_tokens=100_000, batch=1, sparsity=0.05).kv_bytes
    assert sparse == pytest.approx(0.05 * full)


def test_batch_amortizes_weights_not_kv():
    m = _dense()
    sb = bytes_per_step(m, n_tokens=1_000, batch=16, sparsity=1.0)
    assert sb.weight_bytes == pytest.approx(35e9)              # weights read once per step
    assert sb.tokens == 16                                     # 16 tokens produced per step
    single = bytes_per_step(m, n_tokens=1_000, batch=1, sparsity=1.0)
    assert sb.kv_bytes == pytest.approx(single.kv_bytes * 16)  # kv scales with batch


def test_tokens_per_second_serial_vs_overlap():
    m = _dense()
    tps_serial = tokens_per_second(m, n_tokens=100_000, batch=1, sparsity=1.0,
                                   weight_bw=800e9, kv_bw=800e9, overlap=False)
    tps_overlap = tokens_per_second(m, n_tokens=100_000, batch=1, sparsity=1.0,
                                    weight_bw=800e9, kv_bw=800e9, overlap=True)
    assert tps_overlap > tps_serial                            # overlap hides the smaller stream
    assert tps_serial > 0


def test_place_in_tiers_picks_fastest_that_fits():
    tiers = (Tier("vram", bandwidth=800e9, capacity=24 * GiB),
             Tier("ram",  bandwidth=80e9,  capacity=64 * GiB),
             Tier("nvme", bandwidth=6e9,   capacity=2000 * GiB))
    assert place_in_tiers(10 * GiB, tiers).name == "vram"
    assert place_in_tiers(40 * GiB, tiers).name == "ram"
    assert place_in_tiers(500 * GiB, tiers).name == "nvme"


def test_place_in_tiers_returns_slowest_when_nothing_fits():
    tiers = (Tier("vram", 800e9, 24 * GiB), Tier("nvme", 6e9, 100 * GiB))
    t = place_in_tiers(10_000 * GiB, tiers)
    assert t.name == "nvme"   # spills to slowest; caller flags "does not fit"
