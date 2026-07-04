from calc.scenarios import evaluate, ScenarioResult
from calc.model_profiles import MODELS
from calc.hardware_profiles import PROFILES


def test_evaluate_returns_result_with_bottleneck():
    r = evaluate(model=MODELS["dense_70b_q4"], hw=PROFILES["cpu_only"],
                 n_tokens=1_000_000, batch=1, sparsity=1.0)
    assert isinstance(r, ScenarioResult)
    assert r.tokens_per_second > 0
    assert r.kv_tier_name in ("ram", "nvme")
    assert r.weight_tier_name in ("ram", "nvme")


def test_interactive_usability_flag():
    fast = evaluate(MODELS["ssm_3b"], PROFILES["consumer_gpu"], 1_000_000, 1, 1.0)
    assert fast.interactive_usable in (True, False)


def test_sparsity_improves_throughput_for_long_context():
    m, hw = MODELS["dense_70b_q4"], PROFILES["consumer_gpu"]
    full = evaluate(m, hw, 2_000_000, 1, sparsity=1.0).tokens_per_second
    sparse = evaluate(m, hw, 2_000_000, 1, sparsity=0.02).tokens_per_second
    assert sparse > full


def test_ssm_beats_dense_at_huge_context():
    hw = PROFILES["cpu_only"]
    ssm = evaluate(MODELS["ssm_3b"], hw, 30_000_000, 1, 1.0).tokens_per_second
    dense = evaluate(MODELS["dense_70b_q4"], hw, 30_000_000, 1, 1.0).tokens_per_second
    assert ssm > dense   # memoryless state wins the CPU-first / huge-N regime
