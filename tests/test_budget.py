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
