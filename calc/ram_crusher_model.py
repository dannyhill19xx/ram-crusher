"""Quantitative bandwidth/memory model for RAM Crusher feasibility.

Units: bytes, bytes/sec, seconds. Decode is modeled as MEMORY-BOUND:
tok/s ceiling = tokens_per_step / (time to move required bytes per step).
"""
from dataclasses import dataclass

GiB = 1024 ** 3
GB = 1000 ** 3  # vendor bandwidths are decimal GB/s


@dataclass(frozen=True)
class ModelProfile:
    name: str
    n_layers: int
    n_kv_heads: int          # GQA-aware KV heads (== attn heads for MHA)
    head_dim: int
    dtype_bytes: float       # 2.0 fp16 | 1.0 int8 | 0.5 int4
    weight_bytes: float      # total weights in serving dtype
    active_weight_bytes: float = None   # MoE: bytes read/token; None -> dense (== weight_bytes)
    kv_state_bytes: float = 0.0         # SSM/RWKV constant per-seq state; 0 -> classic attention

    def __post_init__(self):
        if self.active_weight_bytes is None:
            object.__setattr__(self, "active_weight_bytes", self.weight_bytes)


def kv_cache_bytes(m: ModelProfile, n_tokens: int, batch: int = 1) -> float:
    """Total KV bytes for `batch` sequences of length `n_tokens`."""
    if m.kv_state_bytes > 0:
        return m.kv_state_bytes * batch
    return 2 * m.n_layers * m.n_kv_heads * m.head_dim * n_tokens * m.dtype_bytes * batch
