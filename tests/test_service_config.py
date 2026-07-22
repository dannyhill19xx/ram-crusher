import struct

from service.config import MODELS, make_budget, RagConfig


def test_model_profiles_exist():
    assert "qwen2.5-7b" in MODELS and "qwen2.5-3b" in MODELS
    assert MODELS["qwen2.5-7b"].weight_bytes > MODELS["qwen2.5-3b"].weight_bytes


def test_budget_positive_and_context_cap_small_for_ttft():
    cfg = RagConfig()
    budget = make_budget(cfg)
    # KV is tiny for a 7B, so the RAM budget alone allows a huge context...
    assert budget.max_context_tokens() > cfg.rag_context_tokens
    # ...but we cap the RAG context small (fast TTFT). context_cap is the effective window.
    assert cfg.rag_context_tokens <= 1024
    # weights fit inside the RAM budget with headroom (else OOM on swap-0)
    assert MODELS[cfg.model_key].weight_bytes < cfg.ram_budget_bytes


def _gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_u32(key, val):
    return _gstr(key) + struct.pack("<I", 4) + struct.pack("<I", val)


def _kv_str(key, val):
    return _gstr(key) + struct.pack("<I", 8) + _gstr(val)


def _tensor_info(name, dims=(1,)):
    out = _gstr(name) + struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    out += struct.pack("<I", 0) + struct.pack("<Q", 0)
    return out


def _write_gguf(path, arch, block_count, n_kv_heads, head_dim):
    kvs = [_kv_str("general.architecture", arch), _kv_u32(f"{arch}.block_count", block_count),
           _kv_u32(f"{arch}.attention.head_count_kv", n_kv_heads),
           _kv_u32(f"{arch}.rope.dimension_count", head_dim)]
    names = []
    for i in range(block_count):
        names += [f"blk.{i}.attn_q.weight", f"blk.{i}.attn_k.weight", f"blk.{i}.attn_v.weight"]
    body = b"".join(kvs)
    tensors = b"".join(_tensor_info(n) for n in names)
    header = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(names))
              + struct.pack("<Q", len(kvs)))
    path.write_bytes(header + body + tensors)


def test_unregistered_model_key_falls_back_to_gguf_auto_detect(tmp_path):
    # A model NOT in MODELS (e.g. a customer's own fine-tune, or any future model we haven't
    # hand-tuned defaults for) must still work -- make_budget() should recover its topology
    # from the GGUF header itself rather than raising KeyError. This is what makes the product
    # independent of any single vendor's model list.
    gguf_path = tmp_path / "some-customer-finetune.gguf"
    _write_gguf(gguf_path, arch="llama", block_count=6, n_kv_heads=4, head_dim=64)
    cfg = RagConfig(model_key="totally-unregistered-model", model_path=str(gguf_path))
    assert cfg.model_key not in MODELS

    budget = make_budget(cfg)
    assert budget.model.n_layers == 6
    assert budget.model.n_kv_heads == 4
    assert budget.model.head_dim == 64
    assert budget.model.weight_bytes == gguf_path.stat().st_size
    assert budget.max_context_tokens() > 0
