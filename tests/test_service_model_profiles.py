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
    """MLA stores ONE compressed latent of 576 elements per layer per token, and reconstructs both
    K and V from it. The dense formula assumes K and V share a dimension, so head_dim is set to
    half of what is really stored and the factor 2 rebuilds it.

    This test asserted 26 * (576 + 512) until 2026-08-06, on the assumption that K and V were
    cached separately. llama.cpp says otherwise, at three context sizes:

        4096 cells -> 117.00 MiB   K (f16): 117.00 MiB, V (f16): 0.00 MiB
        8192 cells -> 234.00 MiB   K (f16): 234.00 MiB, V (f16): 0.00 MiB
       32768 cells -> 936.00 MiB   K (f16): 936.00 MiB, V (f16): 0.00 MiB

    All three are exactly 26 * 576 * 2 bytes per token. V is never allocated.

    Caveat worth knowing before trusting this: it is a property of llama.cpp's MLA path, not of the
    GGUF. A build that materialised K and V would double the cache and the never-swap guard would
    then UNDER-count. If the KV line above ever prints a non-zero V, this profile is wrong."""
    m = MODELS["gigachat3.1-10b-a1.8b"]
    assert kv_growing_bytes_per_token(m) == 26 * 576 * 2.0
    assert kv_cache_bytes(m, 4096) == pytest.approx(117 * 2 ** 20, rel=0.01)


def test_mla_kv_is_far_cheaper_than_per_head_attention_would_be():
    """Why this model suits long context: 32 attention heads with a normal per-head KV cache
    would cost several times MLA's shared 1088-element latent."""
    mla = MODELS["gigachat3.1-10b-a1.8b"]
    per_head_equivalent = 2 * 26 * 32 * 128 * 2.0
    assert kv_growing_bytes_per_token(mla) < per_head_equivalent / 3


def test_mla_is_about_half_the_gqa_baseline_and_still_grows_linearly():
    """Two misconceptions, guarded in both directions, because this profile has now been wrong
    in each of them.

    Until 2026-07-30 the MoE was described as making long context cheap, full stop. That was
    corrected to "MLA is NOT cheaper than the GQA-4 7B" -- which over-corrected, because it rested
    on K and V being cached separately. Measured against llama.cpp they are not: 29 952 bytes per
    token against the 7B's 57 344, i.e. 52%.

    So MLA IS about half the baseline. What it is NOT is free: the cache still grows linearly, and
    at the 262k window this model advertises it reaches 7.3 GiB -- more than the weights. Halving
    a linear cost does not change the regime, it postpones it, and every "long context is cheap
    now" claim has to survive that sentence."""
    mla = kv_growing_bytes_per_token(MODELS["gigachat3.1-10b-a1.8b"])
    gqa = kv_growing_bytes_per_token(MODELS["qwen2.5-7b"])
    assert 0.45 < mla / gqa < 0.60, f"MLA/GQA per-token ratio is {mla / gqa:.3f}"
    # Still linear, and still bigger than the weights at the advertised window.
    assert kv_cache_bytes(MODELS["gigachat3.1-10b-a1.8b-iq3"], 262144) > \
        MODELS["gigachat3.1-10b-a1.8b-iq3"].weight_bytes


def test_moe_weights_do_not_fit_the_8gb_production_vm():
    """Decision-relevant fact, pinned so it cannot change silently: 6.47 GB of weights against
    auto_budget's 6.50 GB budget on an 8 GB box leaves NEGATIVE room for KV, so the guard
    refuses context and n_ctx floors. The MoE needs >=12 GB. If this assertion ever fails,
    either a smaller quant was adopted or auto_budget's headroom changed -- both of which
    change the deployment recommendation in docs/optimization/2026-07-30-moe-corrections.md."""
    from service.config import GB, auto_budget
    m = MODELS["gigachat3.1-10b-a1.8b"]
    small = auto_budget(total_ram_bytes=int(8 * GB), model_key="gigachat3.1-10b-a1.8b")
    assert small["ram_budget_bytes"] - m.weight_bytes - int(0.5 * GB) < 0
    assert small["n_ctx"] == 2048                      # the floor, i.e. "cannot size this box"

    roomy = auto_budget(total_ram_bytes=int(12 * GB), model_key="gigachat3.1-10b-a1.8b")
    room = roomy["ram_budget_bytes"] - m.weight_bytes - int(0.5 * GB)
    assert room > 0 and kv_cache_bytes(m, roomy["n_ctx"]) <= room


# Every profile that reads fewer bytes per step than it stores must be a KNOWN MoE. Listing them
# by name keeps a typo in `active_weight_bytes` -- which would quietly under-reserve memory on a
# box with none to spare -- from passing as an architecture claim.
MOE_PROFILES = {"gigachat3.1-10b-a1.8b", "gigachat3.1-10b-a1.8b-iq3"}


def test_every_documented_moe_declares_fewer_active_bytes_than_total():
    """The whole MoE lever: decode is bandwidth-bound and reads only the active experts."""
    for key in MOE_PROFILES:
        m = MODELS[key]
        assert 0 < m.active_weight_bytes < m.weight_bytes / 4, key


def test_dense_profiles_have_active_equal_to_total():
    for key, profile in MODELS.items():
        if profile.active_weight_bytes != profile.weight_bytes:
            assert key in MOE_PROFILES, f"{key} looks MoE but is not documented as one"


def test_the_iq3_pack_reserves_less_than_the_q4_pack():
    """Separate profiles exist because `weight_bytes` feeds the never-swap guard: reusing the Q4
    figure for the IQ3 pack would over-reserve by 1.6 GB on the 8 GB target."""
    q4, iq3 = MODELS["gigachat3.1-10b-a1.8b"], MODELS["gigachat3.1-10b-a1.8b-iq3"]
    assert iq3.weight_bytes < q4.weight_bytes
    assert (q4.weight_bytes - iq3.weight_bytes) / 2**30 > 1.0, "the two packs are suspiciously close"
    assert (iq3.n_layers, iq3.n_kv_heads, iq3.head_dim) == (q4.n_layers, q4.n_kv_heads, q4.head_dim),         "same architecture, different quantisation -- the KV shape must not differ"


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
