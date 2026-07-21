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
    kv_state_bytes: float = 0.0         # SSM/DeltaNet/RWKV constant per-seq state (fixed, not per-token)
    n_attn_layers: int = None           # layers with a growing classic KV cache; None -> all n_layers
                                        # (hybrid models, e.g. Qwen3.5/Bonsai: 16 attn + 48 SSM of 64)

    def __post_init__(self):
        if self.active_weight_bytes is None:
            object.__setattr__(self, "active_weight_bytes", self.weight_bytes)
        if self.n_attn_layers is None:
            object.__setattr__(self, "n_attn_layers", self.n_layers)


def kv_growing_bytes_per_token(m: ModelProfile) -> float:
    """Marginal KV bytes added per token by the classic-attention layers only
    (excludes the fixed SSM/DeltaNet state, which does not grow with n_tokens)."""
    return 2 * m.n_attn_layers * m.n_kv_heads * m.head_dim * m.dtype_bytes


def kv_cache_bytes(m: ModelProfile, n_tokens: int, batch: int = 1) -> float:
    """Total KV bytes for `batch` sequences of length `n_tokens`: the fixed
    SSM/DeltaNet state (if any) plus the growing classic-attention KV cache
    (if any) — additive, so hybrid models (some layers SSM, some attention)
    are handled by summing both rather than picking one or the other."""
    fixed = m.kv_state_bytes * batch
    growing = kv_growing_bytes_per_token(m) * n_tokens * batch
    return fixed + growing


@dataclass(frozen=True)
class StepBytes:
    weight_bytes: float   # bytes read for weights per decode step (amortized over batch)
    kv_bytes: float       # bytes read for KV per decode step (scales with batch)
    tokens: int           # tokens produced per step (== batch)


def bytes_per_step(m: ModelProfile, n_tokens: int, batch: int = 1,
                   sparsity: float = 1.0) -> StepBytes:
    """Bytes that must move per decode step. Weights are read once per step
    (matmul reuses them across the batch); KV is per-sequence so it scales with batch."""
    weight = m.active_weight_bytes
    fixed = m.kv_state_bytes * batch
    growing = sparsity * kv_growing_bytes_per_token(m) * n_tokens * batch
    kv = fixed + growing
    return StepBytes(weight_bytes=weight, kv_bytes=kv, tokens=batch)


def tokens_per_second(m: ModelProfile, n_tokens: int, batch: int, sparsity: float,
                      weight_bw: float, kv_bw: float, overlap: bool = False) -> float:
    """Memory-bound tok/s ceiling. `overlap=True` assumes weight I/O and KV I/O
    (and compute) run concurrently -> bound by the slowest single stream;
    `overlap=False` sums them (serial)."""
    sb = bytes_per_step(m, n_tokens, batch, sparsity)
    t_w = sb.weight_bytes / weight_bw
    t_kv = sb.kv_bytes / kv_bw if sb.kv_bytes > 0 else 0.0
    t_step = max(t_w, t_kv) if overlap else (t_w + t_kv)
    if t_step <= 0:
        return float("inf")
    return sb.tokens / t_step


@dataclass(frozen=True)
class Tier:
    name: str
    bandwidth: float   # bytes/sec
    capacity: float    # bytes


def place_in_tiers(size_bytes: float, tiers) -> Tier:
    """Return the fastest tier (tiers ordered fast->slow) whose capacity holds
    `size_bytes`; if none fit, return the slowest tier (caller should flag overflow)."""
    for t in tiers:
        if size_bytes <= t.capacity:
            return t
    return tiers[-1]
