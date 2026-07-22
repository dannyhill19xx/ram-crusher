"""Self-hosted (Yandex Cloud VM + local model) vs cloud-API cost model for the
`service/` RAG product -- stage 3 of the "commercial, competitive" review
(the other two: production hardening, quality vs a naive baseline).

Self-hosted is a FIXED monthly cost regardless of query volume; a cloud API
is a MARGINAL per-token cost. Which is cheaper depends entirely on volume --
this module computes the break-even, instead of asserting either is "cheaper"
in the abstract (docs/superpowers/specs/2026-07-07-atlanty-rag-sidecar-design.md
claims "no per-token cost, predictable fixed hardware cost" as a benefit of
self-hosting; that's true, but "fixed" is not automatically "cheaper" -- it's
cheaper only above the break-even volume computed here).

Sourced inputs (checked 2026-07-22, may drift -- re-verify before citing):
- Yandex Cloud Compute: $0.008996/hour per 100%-guaranteed vCPU core,
  $0.003129/hour per GB RAM (standard/Intel platform pricing -- the AMD EPYC
  Genoa/Zen4 platform the design doc targets was still Preview/limited-access
  with no public per-resource rate at check time, so this is the best-available
  proxy, not a confirmed AMD-platform quote).
- Claude pricing (Anthropic, cached 2026-06-24): Sonnet 5 $3/$15 per MTok
  in/out (intro $2/$10 through 2026-08-31), Haiku 4.5 $1/$5 per MTok in/out.
- Self-hosted decode throughput: 6.75 tok/s, MEASURED for a 7B-class int4
  model (PROGRESS.md/SPIKE.md, 9.5x-scale validation) -- but on the project's
  16 GB GPU-less DEV box, NOT the actual Yandex Zen4/4-vCPU production VM
  (that re-measurement is flagged as still-pending in the design doc itself:
  "Phase 0 -- measure, don't guess... re-measured on the VM's Zen4/AVX-512/
  4-vCPU before go-live"). Treat DECODE_TOK_S as an approximation pending that.
"""
from dataclasses import dataclass

MTOK = 1_000_000
HOURS_PER_MONTH = 730  # 365*24/12

# --- Yandex Cloud Compute, standard platform (see module docstring) ---
YC_USD_PER_VCPU_HOUR = 0.008996
YC_USD_PER_GB_RAM_HOUR = 0.003129

# --- Claude API pricing per MTok, cached 2026-06-24 (see module docstring) ---
CLAUDE_SONNET_5_USD_PER_MTOK = (3.00, 15.00)   # (input, output), standard rate
CLAUDE_HAIKU_4_5_USD_PER_MTOK = (1.00, 5.00)

# --- Self-hosted throughput (see module docstring caveat) ---
DECODE_TOK_S = 6.75   # measured 7B-q4, dev box -- NOT yet re-measured on prod VM


def vm_monthly_usd(vcpus: float, ram_gb: float) -> float:
    """Fixed monthly cost of a continuously-running VM (Yandex Cloud rates)."""
    per_hour = vcpus * YC_USD_PER_VCPU_HOUR + ram_gb * YC_USD_PER_GB_RAM_HOUR
    return per_hour * HOURS_PER_MONTH


def api_cost_per_query_usd(input_tokens: int, output_tokens: int,
                           rate_per_mtok=CLAUDE_SONNET_5_USD_PER_MTOK) -> float:
    in_rate, out_rate = rate_per_mtok
    return (input_tokens / MTOK) * in_rate + (output_tokens / MTOK) * out_rate


@dataclass(frozen=True)
class BreakEven:
    vm_monthly_usd: float
    api_cost_per_query_usd: float
    queries_per_month: float   # self-hosted becomes cheaper ABOVE this volume


def breakeven_queries_per_month(vcpus: float, ram_gb: float, input_tokens: int,
                                output_tokens: int,
                                rate_per_mtok=CLAUDE_SONNET_5_USD_PER_MTOK) -> BreakEven:
    """Below this many queries/month, the pay-per-token API is cheaper than
    running a dedicated VM around the clock; above it, self-hosting wins on
    pure compute cost (sovereignty/latency/privacy are separate axes, not
    priced here)."""
    vm_cost = vm_monthly_usd(vcpus, ram_gb)
    per_query = api_cost_per_query_usd(input_tokens, output_tokens, rate_per_mtok)
    return BreakEven(vm_monthly_usd=vm_cost, api_cost_per_query_usd=per_query,
                     queries_per_month=vm_cost / per_query if per_query > 0 else float("inf"))


def self_hosted_capacity_queries_per_month(output_tokens: int,
                                           decode_tok_s: float = DECODE_TOK_S,
                                           utilization: float = 1.0) -> float:
    """Rough ceiling on query volume a single-flight (serial) sidecar can
    physically serve per month, decode-bound (ignores prefill -- prefill is
    typically faster than decode on CPU, so this is an upper bound on
    capacity, not a tight estimate). `utilization` derates for the box not
    running the model 100% of the time (contention with other services,
    idle periods)."""
    seconds_per_query = output_tokens / decode_tok_s
    queries_per_hour = (3600 / seconds_per_query) * utilization
    return queries_per_hour * HOURS_PER_MONTH


# --- Shared multi-tenant VM economics --------------------------------------
#
# service/tenant.py lets several customers share ONE running sidecar (one model
# instance, isolated indexes/config). That changes the break-even math from
# the previous section: a single small tenant below the single-tenant
# break-even volume can still make self-hosting worth it once its SHARE of a
# pooled VM's fixed cost is compared against the API's marginal cost -- as
# long as the tenants' COMBINED query volume still fits the box's single
# decode-bound capacity ceiling (they take turns on the same gen_lock, so
# throughput is additive across tenants, not per-tenant).


@dataclass(frozen=True)
class PooledBreakEven:
    n_tenants: int
    vm_monthly_usd: float             # total VM cost (unchanged by pooling)
    per_tenant_vm_share_usd: float     # vm_monthly_usd / n_tenants
    api_cost_per_query_usd: float
    queries_per_month_per_tenant: float   # break-even volume, PER TENANT, at this pool size


def pooled_breakeven_queries_per_month(vcpus: float, ram_gb: float, input_tokens: int,
                                       output_tokens: int, n_tenants: int,
                                       rate_per_mtok=CLAUDE_SONNET_5_USD_PER_MTOK
                                       ) -> PooledBreakEven:
    """Break-even volume PER TENANT when `n_tenants` customers split one VM's
    fixed cost evenly. Splitting the cost N ways divides the single-tenant
    break-even volume by N -- e.g. at n_tenants=4, a tenant only needs 1/4 the
    query volume of a lone tenant to make self-hosting cheaper than the API
    for their own traffic. This does NOT check whether the pool's combined
    volume still fits the box's decode-bound capacity -- pair with
    max_tenants_within_capacity() for that."""
    if n_tenants < 1:
        raise ValueError("n_tenants must be >= 1")
    vm_cost = vm_monthly_usd(vcpus, ram_gb)
    per_tenant_share = vm_cost / n_tenants
    per_query = api_cost_per_query_usd(input_tokens, output_tokens, rate_per_mtok)
    return PooledBreakEven(
        n_tenants=n_tenants, vm_monthly_usd=vm_cost, per_tenant_vm_share_usd=per_tenant_share,
        api_cost_per_query_usd=per_query,
        queries_per_month_per_tenant=per_tenant_share / per_query if per_query > 0 else float("inf"))


def max_tenants_within_capacity(output_tokens: int, queries_per_month_per_tenant: float,
                                decode_tok_s: float = DECODE_TOK_S,
                                utilization: float = 1.0) -> int:
    """How many tenants of `queries_per_month_per_tenant` volume EACH can share
    one sidecar before their COMBINED traffic exceeds the single-flight
    decode-bound capacity ceiling (self_hosted_capacity_queries_per_month).
    Generation is single-flight (service/app.py's gen_lock) -- tenants take
    turns, so capacity is a shared pool, not per-tenant."""
    if queries_per_month_per_tenant <= 0:
        return 0
    capacity = self_hosted_capacity_queries_per_month(output_tokens, decode_tok_s, utilization)
    return int(capacity // queries_per_month_per_tenant)
