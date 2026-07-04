from calc.model_profiles import MODELS
from calc.ram_crusher_model import ModelProfile, kv_cache_bytes, GiB


def test_models_present():
    for key in ("dense_7b_q4", "dense_70b_q4", "moe_8x7b_q4", "ssm_3b"):
        assert isinstance(MODELS[key], ModelProfile)


def test_ssm_kv_is_constant():
    m = MODELS["ssm_3b"]
    assert kv_cache_bytes(m, 1_000) == kv_cache_bytes(m, 30_000_000)


def test_moe_active_weights_smaller_than_total():
    m = MODELS["moe_8x7b_q4"]
    assert m.active_weight_bytes < m.weight_bytes
