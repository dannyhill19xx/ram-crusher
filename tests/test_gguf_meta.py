"""Builds tiny synthetic GGUF byte blobs (no real model file needed) to verify
ramcrusher.gguf_meta.read_topology recovers the right layer topology --
in particular the attention/SSM split for hybrid architectures like Qwen3.5
(Bonsai-27B: 64 blocks, 16 classic-attention + 48 Gated-DeltaNet)."""
import struct
import pytest
from ramcrusher.gguf_meta import read_topology

_VTYPE = {"u32": 4, "u64": 10, "f32": 6, "str": 8, "arr": 9}


def _gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_u32(key, val):
    return _gstr(key) + struct.pack("<I", _VTYPE["u32"]) + struct.pack("<I", val)


def _kv_str(key, val):
    return _gstr(key) + struct.pack("<I", _VTYPE["str"]) + _gstr(val)


def _tensor_info(name, dims, ggml_type=0, offset=0):
    out = _gstr(name)
    out += struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    out += struct.pack("<I", ggml_type)
    out += struct.pack("<Q", offset)
    return out


def _build_gguf(kvs: list, tensor_names: list) -> bytes:
    body = b"".join(kvs)
    tensors = b"".join(_tensor_info(n, [1]) for n in tensor_names)
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensor_names)) \
        + struct.pack("<Q", len(kvs))
    return header + body + tensors


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_dense_model_has_no_ssm_state_and_full_attn_layers(tmp_path):
    kvs = [
        _kv_str("general.architecture", "qwen2"),
        _kv_u32("qwen2.block_count", 4),
        _kv_u32("qwen2.attention.head_count_kv", 8),
        _kv_u32("qwen2.rope.dimension_count", 128),
    ]
    names = []
    for i in range(4):
        names += [f"blk.{i}.attn_q.weight", f"blk.{i}.attn_k.weight",
                  f"blk.{i}.attn_v.weight", f"blk.{i}.ffn_down.weight"]
    path = _write(tmp_path, "dense.gguf", _build_gguf(kvs, names))

    t = read_topology(path)
    assert t.architecture == "qwen2"
    assert t.n_layers == 4
    assert t.n_attn_layers == 4          # all 4 blocks are classic attention
    assert t.n_kv_heads == 8
    assert t.head_dim == 128
    assert t.kv_state_bytes == 0.0
    assert t.is_hybrid is False


def test_hybrid_model_splits_attention_and_ssm_layers(tmp_path):
    # shape modeled on the real prism-ml/Bonsai-27B-gguf metadata (qwen35):
    # 6 blocks total, blocks {0, 3} are classic attention, the rest are
    # Gated-DeltaNet (ssm_out tensor present, no attn_q).
    kvs = [
        _kv_str("general.architecture", "qwen35"),
        _kv_u32("qwen35.block_count", 6),
        _kv_u32("qwen35.attention.head_count_kv", 4),
        _kv_u32("qwen35.rope.dimension_count", 64),
        _kv_u32("qwen35.ssm.state_size", 128),
        _kv_u32("qwen35.ssm.inner_size", 6144),
        _kv_u32("qwen35.ssm.conv_kernel", 4),
    ]
    names = []
    attn_blocks = {0, 3}
    for i in range(6):
        if i in attn_blocks:
            names += [f"blk.{i}.attn_q.weight", f"blk.{i}.attn_k.weight",
                      f"blk.{i}.attn_v.weight"]
        else:
            names += [f"blk.{i}.ssm_out.weight", f"blk.{i}.ssm_alpha.weight",
                      f"blk.{i}.ssm_conv1d.weight"]
        names.append(f"blk.{i}.ffn_down.weight")
    path = _write(tmp_path, "hybrid.gguf", _build_gguf(kvs, names))

    t = read_topology(path)
    assert t.architecture == "qwen35"
    assert t.n_layers == 6
    assert t.n_attn_layers == 2          # only blocks 0 and 3
    assert t.n_kv_heads == 4
    assert t.head_dim == 64
    assert t.is_hybrid is True
    # per-layer state = (inner_size*state_size + conv_kernel*inner_size) * 4 bytes,
    # summed over the 4 SSM blocks
    per_layer = (6144 * 128 + 4 * 6144) * 4.0
    assert t.kv_state_bytes == pytest.approx(per_layer * 4)


def test_fused_qkv_naming_is_detected_as_attention(tmp_path):
    # Bonsai's real GGUF names some attention blocks with a fused `attn_qkv`
    # tensor instead of separate attn_q/attn_k/attn_v -- must still count as
    # an attention layer, not fall through to the SSM/dense-fallback path.
    kvs = [
        _kv_str("general.architecture", "qwen35"),
        _kv_u32("qwen35.block_count", 2),
        _kv_u32("qwen35.attention.head_count_kv", 4),
        _kv_u32("qwen35.rope.dimension_count", 64),
        _kv_u32("qwen35.ssm.state_size", 128),
        _kv_u32("qwen35.ssm.inner_size", 6144),
        _kv_u32("qwen35.ssm.conv_kernel", 4),
    ]
    names = ["blk.0.attn_qkv.weight", "blk.0.ffn_down.weight",
             "blk.1.ssm_out.weight", "blk.1.ffn_down.weight"]
    path = _write(tmp_path, "fused.gguf", _build_gguf(kvs, names))

    t = read_topology(path)
    assert t.n_attn_layers == 1
    assert t.is_hybrid is True


def test_truncated_header_does_not_crash_and_uses_what_it_parsed(tmp_path):
    kvs = [
        _kv_str("general.architecture", "qwen2"),
        _kv_u32("qwen2.block_count", 2),
        _kv_u32("qwen2.attention.head_count_kv", 2),
        _kv_u32("qwen2.rope.dimension_count", 32),
    ]
    names = [f"blk.{i}.attn_q.weight" for i in range(2)]
    full = _build_gguf(kvs, names)
    path = _write(tmp_path, "truncated.gguf", full)

    # simulate a header-budget cut mid-file (as a real remote range-fetch might)
    t = read_topology(path, max_bytes=len(full) - 5)
    assert t.architecture == "qwen2"    # early metadata still recovered
