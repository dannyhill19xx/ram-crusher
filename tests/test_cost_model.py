import pytest
from calc.cost_model import (vm_monthly_usd, api_cost_per_query_usd,
                             breakeven_queries_per_month,
                             self_hosted_capacity_queries_per_month,
                             HOURS_PER_MONTH)


def test_vm_monthly_usd_sums_vcpu_and_ram_at_yandex_rates():
    # 4 vCPU * 0.008996 + 16 GB * 0.003129 = 0.035984 + 0.050064 = 0.086048 $/h
    monthly = vm_monthly_usd(vcpus=4, ram_gb=16)
    assert monthly == pytest.approx(0.086048 * HOURS_PER_MONTH, rel=1e-6)
    assert monthly == pytest.approx(62.815, abs=0.01)


def test_api_cost_per_query_uses_input_and_output_rates_separately():
    # 600 in / 80 out at Sonnet 5 standard $3/$15 per MTok
    cost = api_cost_per_query_usd(600, 80, rate_per_mtok=(3.00, 15.00))
    assert cost == pytest.approx(600/1e6*3.00 + 80/1e6*15.00)


def test_breakeven_is_fixed_cost_over_marginal_cost():
    be = breakeven_queries_per_month(vcpus=4, ram_gb=16, input_tokens=600,
                                     output_tokens=80,
                                     rate_per_mtok=(3.00, 15.00))
    assert be.vm_monthly_usd == pytest.approx(62.815, abs=0.01)
    assert be.queries_per_month == pytest.approx(be.vm_monthly_usd / be.api_cost_per_query_usd)


def test_breakeven_lower_with_cheaper_api_model():
    # Haiku is cheaper per token than Sonnet -> takes MORE self-hosted queries
    # to catch up (a higher break-even volume), not fewer.
    be_sonnet = breakeven_queries_per_month(4, 16, 600, 80, rate_per_mtok=(3.00, 15.00))
    be_haiku = breakeven_queries_per_month(4, 16, 600, 80, rate_per_mtok=(1.00, 5.00))
    assert be_haiku.queries_per_month > be_sonnet.queries_per_month


def test_self_hosted_capacity_scales_with_decode_speed():
    cap_slow = self_hosted_capacity_queries_per_month(output_tokens=80, decode_tok_s=6.75)
    cap_fast = self_hosted_capacity_queries_per_month(output_tokens=80, decode_tok_s=13.5)
    assert cap_fast == pytest.approx(cap_slow * 2)


def test_self_hosted_capacity_derates_with_utilization():
    full = self_hosted_capacity_queries_per_month(80, decode_tok_s=6.75, utilization=1.0)
    half = self_hosted_capacity_queries_per_month(80, decode_tok_s=6.75, utilization=0.5)
    assert half == pytest.approx(full * 0.5)
