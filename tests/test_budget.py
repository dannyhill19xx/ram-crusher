import pytest
from calc.ram_crusher_model import ModelProfile
from ramcrusher.budget import MemoryBudget


def _model():
    # kv/token = 2*L*kv_heads*head_dim*dtype = 2*2*1*1*1 = 4 bytes; weights 1000 B
    return ModelProfile(name="t", n_layers=2, n_kv_heads=1, head_dim=1,
                        dtype_bytes=1.0, weight_bytes=1000.0)


def test_per_token_kv_bytes():
    mb = MemoryBudget(ram_budget_bytes=2000, model=_model(), headroom_frac=0.0)
    assert mb.per_token_kv_bytes() == pytest.approx(4.0)


def test_max_context_tokens_and_fits_guard():
    mb = MemoryBudget(ram_budget_bytes=2000, model=_model(), headroom_frac=0.0)
    # (2000 - 1000 weights) / 4 = 250
    assert mb.max_context_tokens() == 250
    assert mb.fits(250) is True
    assert mb.fits(251) is False        # the never-swap guard rejects overflow


def test_headroom_reserved():
    mb = MemoryBudget(ram_budget_bytes=2000, model=_model(), headroom_frac=0.15)
    # (2000*0.85 - 1000) / 4 = 700/4 = 175
    assert mb.max_context_tokens() == 175


def test_weights_exceed_budget_gives_zero_and_never_fits():
    big = ModelProfile(name="big", n_layers=2, n_kv_heads=1, head_dim=1,
                       dtype_bytes=1.0, weight_bytes=5000.0)
    mb = MemoryBudget(ram_budget_bytes=2000, model=big, headroom_frac=0.0)
    assert mb.max_context_tokens() == 0
    assert mb.fits(1) is False


def _hybrid_model():
    # 4 layers total, only 2 are classic attention (n_attn_layers=2); the other 2
    # are fixed-state (SSM/DeltaNet), represented by kv_state_bytes=100 (constant).
    # growing kv/token = 2*2*1*1*1 = 4 bytes (same per-token rate as _model()'s
    # n_layers=2 case, but here it's n_attn_layers=2 out of a 4-layer model).
    return ModelProfile(name="hybrid", n_layers=4, n_attn_layers=2, n_kv_heads=1,
                        head_dim=1, dtype_bytes=1.0, weight_bytes=1000.0,
                        kv_state_bytes=100.0)


def test_hybrid_per_token_kv_bytes_excludes_fixed_ssm_state():
    mb = MemoryBudget(ram_budget_bytes=2000, model=_hybrid_model(), headroom_frac=0.0)
    # only the growing (attention-layer) part is "per token" -- fixed SSM state
    # is a constant footprint, not a per-token multiplier
    assert mb.per_token_kv_bytes() == pytest.approx(4.0)


def test_hybrid_budget_subtracts_fixed_ssm_state_like_weights():
    mb = MemoryBudget(ram_budget_bytes=2000, model=_hybrid_model(), headroom_frac=0.0)
    # (2000 - 1000 weights - 100 fixed ssm state) / 4 per-token = 225
    assert mb.max_context_tokens() == 225
    assert mb.fits(225) is True
    assert mb.fits(226) is False
