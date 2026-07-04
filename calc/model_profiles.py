"""Library of LLM architecture profiles used by the feasibility model.

NOTE: architecture numbers (layers, kv heads, head_dim, weight sizes,
active-expert bytes, SSM state size) are representative of public models and
MUST be source-footnoted in SOURCES.md (Task 12).
"""
from calc.ram_crusher_model import ModelProfile

GB = 1000 ** 3

MODELS = {
    # Llama-3-8B-class, int4 weights (~4.5 GB), GQA 8 kv heads, 32 layers, head_dim 128
    "dense_7b_q4": ModelProfile("dense-7B-q4", n_layers=32, n_kv_heads=8, head_dim=128,
                                dtype_bytes=0.5, weight_bytes=4.5 * GB),
    # Llama-3-70B-class, int4 (~35 GB), GQA 8 kv heads, 80 layers, head_dim 128
    "dense_70b_q4": ModelProfile("dense-70B-q4", n_layers=80, n_kv_heads=8, head_dim=128,
                                 dtype_bytes=0.5, weight_bytes=35 * GB),
    # Mixtral-8x7B-class MoE, int4: ~24 GB total, ~2 experts active -> ~6.5 GB read/token
    "moe_8x7b_q4": ModelProfile("moe-8x7B-q4", n_layers=32, n_kv_heads=8, head_dim=128,
                                dtype_bytes=0.5, weight_bytes=24 * GB,
                                active_weight_bytes=6.5 * GB),
    # SSM/RWKV-class 3B: constant recurrent state (order MBs), no KV growth
    "ssm_3b": ModelProfile("ssm-3B", n_layers=24, n_kv_heads=0, head_dim=0,
                           dtype_bytes=2.0, weight_bytes=6 * GB, kv_state_bytes=16e6),
}
