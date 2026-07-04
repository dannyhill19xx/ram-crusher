"""Scenario evaluation: place weights + KV in the memory hierarchy and compute
the memory-bound tok/s ceiling for a (model, hardware, N, batch, sparsity) point.

Modeling notes / simplifications (documented for the report):
- `sparsity` reduces the KV bytes READ per step (sparse/eviction attention). It
  does NOT reduce the KV bytes STORED for tier placement here; placement uses the
  full KV footprint (conservative). A future refinement can let eviction shrink
  the resident footprint so it fits a faster tier.
- Decode is memory-bound; compute-bound prefill is out of scope for this phase.
"""
from dataclasses import dataclass
from calc.ram_crusher_model import (ModelProfile, kv_cache_bytes, bytes_per_step,
                                     place_in_tiers)

INTERACTIVE_MIN_TPS = 10.0   # tok/s below which single-user chat feels unusable (documented)


@dataclass(frozen=True)
class ScenarioResult:
    tokens_per_second: float
    kv_tier_name: str
    weight_tier_name: str
    kv_bytes_total: float
    interactive_usable: bool


def evaluate(model: ModelProfile, hw, n_tokens: int, batch: int = 1,
             sparsity: float = 1.0, overlap: bool = True) -> ScenarioResult:
    """Place weights + KV in the fastest tiers that fit, then compute the
    memory-bound tok/s ceiling using each object's resident tier bandwidth."""
    kv_total = kv_cache_bytes(model, n_tokens, batch)
    w_tier = place_in_tiers(model.active_weight_bytes, hw.tiers)
    kv_tier = place_in_tiers(kv_total, hw.tiers)
    sb = bytes_per_step(model, n_tokens, batch, sparsity)
    t_w = sb.weight_bytes / w_tier.bandwidth
    t_kv = (sb.kv_bytes / kv_tier.bandwidth) if sb.kv_bytes > 0 else 0.0
    t_step = max(t_w, t_kv) if overlap else (t_w + t_kv)
    tps = sb.tokens / t_step if t_step > 0 else float("inf")
    return ScenarioResult(
        tokens_per_second=tps,
        kv_tier_name=kv_tier.name,
        weight_tier_name=w_tier.name,
        kv_bytes_total=kv_total,
        interactive_usable=tps >= INTERACTIVE_MIN_TPS,
    )
