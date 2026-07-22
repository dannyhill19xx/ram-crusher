import pytest
from calc.cost_model import (vm_monthly_usd, api_cost_per_query_usd,
                             breakeven_queries_per_month,
                             self_hosted_capacity_queries_per_month,
                             pooled_breakeven_queries_per_month,
                             max_tenants_within_capacity,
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


def test_pooled_breakeven_divides_volume_needed_by_pool_size():
    # 4 tenants sharing one VM each need only 1/4 the query volume of a lone
    # tenant to make self-hosting cheaper than the API for their own traffic.
    solo = pooled_breakeven_queries_per_month(4, 16, 600, 80, n_tenants=1,
                                              rate_per_mtok=(3.00, 15.00))
    pooled = pooled_breakeven_queries_per_month(4, 16, 600, 80, n_tenants=4,
                                                rate_per_mtok=(3.00, 15.00))
    assert solo.vm_monthly_usd == pooled.vm_monthly_usd    # same VM, same total cost
    assert pooled.per_tenant_vm_share_usd == pytest.approx(solo.vm_monthly_usd / 4)
    assert pooled.queries_per_month_per_tenant == pytest.approx(
        solo.queries_per_month_per_tenant / 4)


def test_pooled_breakeven_matches_solo_breakeven_at_n_tenants_1():
    solo = breakeven_queries_per_month(4, 16, 600, 80, rate_per_mtok=(3.00, 15.00))
    pooled = pooled_breakeven_queries_per_month(4, 16, 600, 80, n_tenants=1,
                                                rate_per_mtok=(3.00, 15.00))
    assert pooled.queries_per_month_per_tenant == pytest.approx(solo.queries_per_month)


def test_pooled_breakeven_rejects_zero_or_negative_tenants():
    with pytest.raises(ValueError):
        pooled_breakeven_queries_per_month(4, 16, 600, 80, n_tenants=0)


def test_max_tenants_within_capacity_divides_total_capacity_by_per_tenant_volume():
    capacity = self_hosted_capacity_queries_per_month(80, decode_tok_s=6.75)
    # 10 tenants each using a tenth of total capacity should fit exactly (floor).
    per_tenant_volume = capacity / 10
    assert max_tenants_within_capacity(80, per_tenant_volume, decode_tok_s=6.75) == 10


def test_max_tenants_within_capacity_is_zero_for_nonpositive_volume():
    assert max_tenants_within_capacity(80, 0, decode_tok_s=6.75) == 0
