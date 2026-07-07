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
