"""Tests for the SERVED model profiles that feed MemoryBudget (the never-swap guard).

(calc/'s research profiles are covered by tests/test_model_profiles.py; these are the ones
describing real deployments in service/config.py.)

The guard's job is to refuse a context that would push the box into swap. It can only do that
if the profile's KV arithmetic matches what llama.cpp actually allocates. On 2026-07-29 it did
not: every served profile declared int4 KV (dtype_bytes=0.5) while the service runs default f16
KV, so the guard under-counted the cache 4x. These tests pin the invariant.
"""
import dataclasses

import pytest

from calc.ram_crusher_model import kv_cache_bytes, kv_growing_bytes_per_token
from service.config import MODELS, RagConfig, make_budget


def test_every_served_profile_models_f16_kv():
    """The service sets no -ctk/-ctv, so llama.cpp stores f16 (2 bytes). A profile claiming
    int4 KV would let the guard authorise ~4x the context that actually fits."""
    for key, profile in MODELS.items():
        assert profile.dtype_bytes == 2.0, (
            f"{key} declares dtype_bytes={profile.dtype_bytes}; the service runs f16 KV. "
            f"If KV quantization was enabled, update RagConfig in the same commit.")


def test_kv_estimate_matches_the_engine_formula_for_a_gqa_model():
    """Qwen2.5-7B: 28 layers x 4 KV heads x 128 dim, K and V, 2 bytes."""
    m = MODELS["qwen2.5-7b"]
    assert kv_growing_bytes_per_token(m) == 2 * 28 * 4 * 128 * 2.0
    assert kv_cache_bytes(m, 2048) == pytest.approx(117.4e6, rel=0.01)


def test_mla_profile_reconstructs_the_true_per_token_kv_size():
    """MLA stores K=576 and V=512 elements per layer per token (1088 total). The dense formula
    assumes K and V share a dimension, so head_dim is set to their mean and the factor 2 rebuilds
    the real total -- this test is what makes that modelling convention safe to rely on."""
    m = MODELS["gigachat3.1-10b-a1.8b"]
    assert kv_growing_bytes_per_token(m) == 26 * (576 + 512) * 2.0


def test_mla_kv_is_far_cheaper_than_per_head_attention_would_be():
    """Why this model suits long context: 32 attention heads with a normal per-head KV cache
    would cost several times MLA's shared 1088-element latent."""
    mla = MODELS["gigachat3.1-10b-a1.8b"]
    per_head_equivalent = 2 * 26 * 32 * 128 * 2.0
    assert kv_growing_bytes_per_token(mla) < per_head_equivalent / 3


def test_moe_profile_declares_fewer_active_bytes_than_total():
    """The whole MoE lever: decode is bandwidth-bound and reads only the active experts."""
    m = MODELS["gigachat3.1-10b-a1.8b"]
    assert 0 < m.active_weight_bytes < m.weight_bytes / 4


def test_dense_profiles_have_active_equal_to_total():
    for key, profile in MODELS.items():
        if profile.active_weight_bytes != profile.weight_bytes:
            assert key == "gigachat3.1-10b-a1.8b", f"{key} looks MoE but is not documented as one"


def test_budget_guard_builds_for_every_profile():
    """A profile MemoryBudget cannot consume is worse than a wrong one: it fails at boot."""
    for key in MODELS:
        cfg = RagConfig()
        cfg.model_key = key
        assert make_budget(cfg) is not None


def test_the_kv_dtype_fix_made_the_guard_stricter_not_looser():
    """Direction check on the 2026-07-29 correction: f16 must cost MORE than int4, so the
    corrected guard permits LESS context. A "fix" that loosened a safety guard would be a bug."""
    m = MODELS["qwen2.5-7b"]
    old = dataclasses.replace(m, dtype_bytes=0.5)
    assert kv_cache_bytes(m, 131072) > kv_cache_bytes(old, 131072)
    assert kv_cache_bytes(m, 131072) / kv_cache_bytes(old, 131072) == pytest.approx(4.0)
