"""Sidecar config: model profiles, MemoryBudget (never-OOM guard, spec §9), tunables.
All overridable by env (RAG_*). The container also sets a hard mem_limit; MemoryBudget
is the in-process guard so we degrade before the OS OOM-kills us on swap-0."""
import os
from dataclasses import dataclass

from calc.ram_crusher_model import ModelProfile
from ramcrusher.budget import MemoryBudget

GB = 1000 ** 3

# Q4_K_M weight sizes are approximate; verified against the GGUF at load. GQA-aware KV heads.
#
# `dtype_bytes` is the KV CACHE element size, not the weight quantization (weights are given
# separately as weight_bytes). Every entry here used to say 0.5 (int4) while the service runs
# llama.cpp with its default f16 KV and sets no -ctk/-ctv — so MemoryBudget, the never-swap
# guard, under-counted the KV cache by exactly 4x. Harmless at the shipped n_ctx=2048 (29 MB
# claimed vs 118 MB real for the 7B) and dangerous at the context lengths this project exists
# for: at 128k it is 1.9 GB claimed vs 7.5 GB real, i.e. the guard would authorise a context
# that OOMs the box. Corrected to 2.0 on 2026-07-29. If KV quantization is ever enabled
# (-ctk q8_0), change this field IN THE SAME COMMIT.
MODELS = {
    # NOTE: qwen2.5-3b is license qwen-research (NON-COMMERCIAL) — do NOT ship it for a paid
    # club. 7b is Apache-2.0. The RU-adapted models below are Apache-2.0 + Russian-dense tokenizer.
    "qwen2.5-7b": ModelProfile(name="qwen2.5-7b-instruct-q4", n_layers=28, n_kv_heads=4,
                               head_dim=128, dtype_bytes=2.0, weight_bytes=int(4.7 * GB)),
    "qwen2.5-3b": ModelProfile(name="qwen2.5-3b-instruct-q4", n_layers=36, n_kv_heads=2,
                               head_dim=128, dtype_bytes=2.0, weight_bytes=int(2.0 * GB)),
    # variant B — Russian-dense tokenizer, Apache-2.0, first-party GGUF (verified 2026-07-09):
    "ruadapt-qwen3-4b": ModelProfile(name="ruadapt-qwen3-4b-instruct-q4", n_layers=36, n_kv_heads=8,
                                     head_dim=128, dtype_bytes=2.0, weight_bytes=int(2.6 * GB)),
    "t-lite-2.1": ModelProfile(name="t-lite-it-2.1-q4", n_layers=36, n_kv_heads=8,
                               head_dim=128, dtype_bytes=2.0, weight_bytes=int(5.1 * GB)),
    # MoE + MLA + RU-native tokenizer, MIT, first-party GGUF (measured 2026-07-29:
    # decode 15.0 t/s vs the 7B's 7.3 while being a LARGER 10.67B model -- decode reads only
    # the ~1.8B active params. See docs/optimization/2026-07-29-moe-gigachat.md).
    # Metadata read from the GGUF: block_count 26, head_count_kv 1, key_length 576,
    # value_length 512, kv_lora_rank 512, 64 experts / 4 used + 1 shared, context_length 262144.
    #
    # head_dim=288 is a MODELLING CONVENTION, not a real head size: kv_growing_bytes_per_token
    # computes 2*layers*kv_heads*head_dim*dtype, so head_dim must be set to half of whatever is
    # actually stored per layer per token.
    #
    # It was 544 (the mean of K=576 and V=512, reconstructing 1088) until 2026-08-06, on the
    # assumption that MLA stores K and V separately. MEASURED against llama.cpp, it does not:
    #     llama_kv_cache: size = 936.00 MiB (32768 cells, 26 layers), K (f16): 936.00 MiB,
    #                                                                V (f16):   0.00 MiB
    # 936 MiB / 32768 / 26 = 1152 bytes = 576 elements. Only the compressed K latent is stored and
    # V is reconstructed from it, so 288*2 = 576 is right and 544 over-reserved KV by 1.89x --
    # 1768 MiB claimed against 936 MiB real at 32k. It erred safe (the never-swap guard reserved
    # too much), which is exactly why nothing caught it.
    "gigachat3.1-10b-a1.8b": ModelProfile(
        name="gigachat3.1-10b-a1.8b-q4_K_M", n_layers=26, n_kv_heads=1, head_dim=288,
        dtype_bytes=2.0, weight_bytes=6_474_702_976,
        # Bytes read per decode step. Derived from the advertised active/total param ratio
        # (1.8B of 10.67B) applied to the quantized file size -- an estimate, not a measurement;
        # the measured 15.0 t/s implies ~16 GB/s effective, inside this box's measured 23-34 GB/s
        # band once MoE's scattered expert gather is accounted for.
        active_weight_bytes=int(6_474_702_976 * 1.8 / 10.67)),
    # Same architecture, imatrix-quantised from bf16 to ~3.4 bits. Separate profile because
    # `weight_bytes` feeds the never-swap guard, and reusing the Q4 figure would over-reserve by
    # 1.6 GB on a box chosen for having little to spare. Measured 2026-08-05: 4.43 GB file,
    # 5.04 GB resident (114% -- the Q4 pack measured 149%), which is what lets a 10.7 B model sit
    # on the 8 GB target at all.
    "gigachat3.1-10b-a1.8b-iq3": ModelProfile(
        name="gigachat3.1-10b-a1.8b-i1-IQ3_M", n_layers=26, n_kv_heads=1, head_dim=288,
        dtype_bytes=2.0, weight_bytes=4_756_340_736,
        active_weight_bytes=int(4_756_340_736 * 1.8 / 10.67)),
}


@dataclass
class RagConfig:
    # Default model, switched from qwen2.5-7b on 2026-08-06. GigaChat wins on four measured axes
    # at once: decode 15.0 t/s against the 7B's 7.3 (MoE reads ~1.8B active of 10.67B), a smaller
    # resident footprint (5.04 GB, 114% of file, against the Q4 pack's 149%), a Russian-native
    # tokenizer, and MIT rather than Apache-2.0. It also declares 262144 tokens of context where
    # the 7B declares 32768 -- which is the regime this project exists for.
    model_key: str = os.getenv("RAG_MODEL", "gigachat3.1-10b-a1.8b-iq3")
    model_path: str = os.getenv("RAG_MODEL_PATH",
                                "models/GigaChat3.1-10B-A1.8B-bf16.i1-IQ3_M.gguf")
    # RAM the sidecar is allowed to use (must match the container mem_limit).
    ram_budget_bytes: int = int(float(os.getenv("RAG_RAM_BUDGET_GB", "8")) * GB)
    # RAG context budget: small => fast TTFT, but too small clips chunks and starves grounding
    # (2026 repos send 3-8 full chunks). ~448 balances TTFT vs faithfulness on this box.
    rag_context_tokens: int = int(os.getenv("RAG_CONTEXT_TOKENS", "448"))
    # Unit that `rag_context_tokens` is spent in. "exact" = the model's own tokenizer
    # (vocab-only load, ~1s/89MB, the honest default for a token-labelled budget); "words" =
    # the historical whitespace-word proxy, which on Russian admits ~3.2x the tokens it claims
    # and so multiplies prefill/TTFT by the same factor; a float (e.g. "3.2") = calibrated
    # estimate without loading a tokenizer. Kept configurable because changing the unit changes
    # how much context fits, i.e. it is a quality/latency trade an operator must own.
    budget_unit: str = os.getenv("RAG_BUDGET_UNIT", "exact")
    n_ctx: int = int(os.getenv("RAG_N_CTX", "2048"))          # llama.cpp KV cap (bounds RAM)
    max_tokens: int = int(os.getenv("RAG_MAX_TOKENS", "384"))  # bound decode time
    retrieve_k: int = int(os.getenv("RAG_RETRIEVE_K", "20"))   # retrieve wide, rerank cuts down
    rerank_top: int = int(os.getenv("RAG_RERANK_TOP", "5"))    # keep few chunks -> small prompt
    # drop reranked chunks below this cross-encoder score (None=off; tune on a RU golden set).
    rerank_min_score: float = (lambda v: float(v) if v else None)(os.getenv("RAG_RERANK_MIN_SCORE", ""))
    # Cross-encoder rerank is OFF by default: measured (spike/atlanty_retrieval_eval.py) the
    # off-the-shelf multilingual FlashRank reranker HURTS Russian (recall@3 1.00 -> 0.67), demoting
    # correct hits. Hybrid (BM25+dense RRF) alone ranks better. Enable only with a validated RU
    # reranker (e.g. bge-reranker-v2-m3).
    rerank_enabled: bool = os.getenv("RAG_RERANK", "0") != "0"
    pg_dsn: str = os.getenv("RAG_PG_DSN", "")
    # Alternative corpus source: a local markdown/Obsidian vault instead of Postgres
    # (service/vault.py). "" = use pg_dsn as before; set to skip Postgres entirely.
    vault_dir: str = os.getenv("RAG_VAULT_DIR", "")
    # P3 (upsell): route TRUE single-prompt long context (KV > RAM) to the sparse-KV fork engine on a
    # GPU/large box. CPU default keeps the map-reduce path (service/summarize.py). See
    # docs/legal/CAPABILITIES.md for the honest CPU-vs-GPU tradeoff.
    long_context: bool = os.getenv("RAG_LONG_CONTEXT", "0") != "0"
    threads: int = int(os.getenv("RAG_THREADS", "4"))
    # Label placed before the retrieved context in the system turn. Neutral by default because this
    # engine serves every tenant: naming one customer here puts their vocabulary in another's prompt
    # (it read "Контекст из базы клуба:" until 2026-07-31, so the legal appliance told the model its
    # contract evidence came from a social club). A tenant overrides it in their own config.
    context_lead: str = os.getenv("RAG_CONTEXT_LEAD", "Контекст:")
    # Chat template. Empty means "use the template embedded in the GGUF", which is the only
    # template guaranteed to match the weights; naming one here is a guess about the model.
    #
    # The default was "chatml" until 2026-08-06 and it is WRONG for GigaChat, measured: chatml's
    # <|im_end|> is not this model's stop token, so decoding never terminates and the answer
    # degenerates into the same sentence repeated until max_tokens. It looks like a correct answer
    # if you read only the first line. The GGUF's own template answered in 18 tokens and stopped.
    # "chatml" remains available for models whose GGUF carries no template.
    chat_format: str = os.getenv("RAG_CHAT_FORMAT", "")
    threads_batch: int = int(os.getenv("RAG_THREADS_BATCH", "4"))  # prefill (compute-bound)
    # Prompt-lookup (n-gram) decoding: lossless, but CPU gain is workload-dependent and
    # measured SLOWER in one local test — default OFF; enable (e.g. 10) only if a VM
    # measurement shows a decode win for your answer/context echo pattern.
    prompt_lookup_tokens: int = int(os.getenv("RAG_PROMPT_LOOKUP", "0"))
    cache_threshold: float = float(os.getenv("RAG_CACHE_THRESHOLD", "0.95"))  # semantic answer cache
    # Hybrid retrieval (BM25 + dense, RRF): dense recovers paraphrase/synonym hits BM25 misses.
    hybrid: bool = os.getenv("RAG_HYBRID", "1") != "0"
    embed_model: str = os.getenv("RAG_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    dense_weight: float = float(os.getenv("RAG_DENSE_WEIGHT", "0.7"))  # RRF weight; BM25 stays 1.0
    # Magnitude veto that restores hybrid retrieval's ability to say "nothing matched". RRF scores
    # every chunk by RANK, so no chunk ever scores 0 and the abstain path is unreachable; with this
    # floor, a query where BM25 found nothing AND dense top-1 similarity is below the floor returns
    # an EMPTY context, so the model abstains instead of being grounded in noise.
    #
    # OFF by default because the trade is real and measured (2026-07-30):
    #   synthetic hard eval (bench/ru_eval.py, 10 unanswerable queries):
    #       abstain precision 0.000 -> 0.700 at NO cost to recall@3 (0.789) or MRR (0.673)
    #   real club eval (8 docs, 10 answerable queries):
    #       recall@3 1.000 -> 0.900, MRR 0.883 -> 0.783 — one query ("куда сходить на этой неделе",
    #       BM25 0.000 / dense 0.354) is wrongly vetoed
    # So it trades ~10% recall on answerable queries for a large drop in confabulation risk on
    # unanswerable ones. Turn it ON where a wrong answer costs more than a missing one (the legal
    # appliance: a confident wrong contract term is worse than "нет информации"); leave it OFF for
    # a chatty assistant. 0.55 was the measured optimum; 0.60 starts costing real recall.
    dense_abstain_floor: float = (lambda v: float(v) if v else None)(
        os.getenv("RAG_DENSE_ABSTAIN_FLOOR", ""))
    # Generation backend: inproc (llama-cpp-python) | llama-server (native C++) | ollama (Go).
    # Same engine => same tok/s; server backends isolate the model in a separate process.
    llm_backend: str = os.getenv("RAG_LLM_BACKEND", "inproc")
    llm_url: str = os.getenv("RAG_LLM_URL", "http://127.0.0.1:8080")
    ollama_model: str = os.getenv("RAG_OLLAMA_MODEL", "qwen2.5:3b")
    # Bearer-token auth on /chat + /reindex ("" = disabled -- matches prior behavior for
    # local dev/tests; the .NET caller must send `Authorization: Bearer <key>` in prod).
    # /health stays open (orchestrator/load-balancer probes don't carry credentials).
    api_key: str = os.getenv("RAG_API_KEY", "")
    # Per-key request budget: caps how often /chat can be hit (protects the single 4-vCPU
    # box from a caller bug/retry-storm; the gen_lock already serializes generation, this
    # additionally rejects EXCESS callers fast instead of queuing them all behind the lock).
    rate_limit_per_min: int = int(os.getenv("RAG_RATE_LIMIT_PER_MIN", "0"))  # 0 = disabled


def make_budget(cfg: RagConfig) -> MemoryBudget:
    return MemoryBudget(ram_budget_bytes=cfg.ram_budget_bytes, model=MODELS[cfg.model_key])


def detect_total_ram_bytes() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        return 0


def auto_budget(total_ram_bytes: int | None = None, model_key: str = "gigachat3.1-10b-a1.8b-iq3") -> dict:
    """Size the appliance to the detected box so it 'just works' without hand-tuning: reserve OS +
    page-cache headroom, fit the model weights, give the rest to the KV context. Returns
    {ram_budget_bytes, n_ctx, total_ram_bytes}. n_ctx is clamped to [2048, 131072] and a multiple of
    512. If the weights don't fit the budget, n_ctx floors at 2048 (caller should pick a smaller model)."""
    total = total_ram_bytes or detect_total_ram_bytes() or int(8 * GB)
    m = MODELS.get(model_key, MODELS["gigachat3.1-10b-a1.8b-iq3"])
    os_headroom = max(int(1.5 * GB), int(0.15 * total))            # OS + page cache room
    budget = max(int(2 * GB), total - os_headroom)
    kv_per_tok = 2 * m.n_layers * m.n_kv_heads * m.head_dim * m.dtype_bytes   # GQA-aware bytes/token
    kv_room = max(0, budget - m.weight_bytes - int(0.5 * GB))      # minus compute-buffer headroom
    n_ctx = int(kv_room / kv_per_tok) if kv_per_tok else 2048
    n_ctx = max(2048, min(131072, (n_ctx // 512) * 512))
    return {"ram_budget_bytes": budget, "n_ctx": n_ctx, "total_ram_bytes": total}


# --------------------------------------------------------------------- deployment profiles
#
# Two shipped configurations, because customer hardware varies and the right answer genuinely
# flips between them. Measured 2026-08-07 on the dev box (Tiger Lake 4c/8t), same model family,
# same prompt, two repetitions each -- the deltas below are far outside this box's noise band
# (which is wide: repeated identical work spanned 8.5-13.2 t/s over one session).
#
#                       prefill t/s      decode t/s     RSS peak
#   IQ3_M   ctx 4096    13.2 / 12.4      7.7 / 5.8      4275 MiB
#   Q4_K_M  ctx 4096    36.3 / 35.0     12.0 /  8.4        --
#   IQ3_M   ctx 32768      11.3            --          5106 MiB
#   Q4_K_M  ctx 32768      27.0            --          8405 MiB
#
# The finding that decides the split: on the in-process (mainline llama.cpp) path Q4_K_M is 2.8x
# faster on prefill and 1.6x on decode than IQ3_M, on the SAME model, because i-quants pay for
# their smaller files with an expensive dequantisation step and prefill is compute-bound.
#
# THAT IS A PROPERTY OF THE RUNTIME, NOT OF THE FORMAT -- established the next day and left here
# because it is the more useful warning. Measured 2026-08-07 with llama-bench against the
# ik_llama.cpp fork's IQK kernels (see native/build_ik_llama.sh):
#
#                        prefill pp512      decode tg32
#     fork    / IQ3_M        73.65             7.35
#     mainline/ IQ3_M        12.65             7.80
#     fork    / Q4_K_M       69.12            16.03
#     mainline/ Q4_K_M       40.94            18.64
#
# Under the fork IQ3_M is the FASTER of the two packs. So the "IQ3_M is the slow one" sentence is
# true of the shipped runtime and false in general, and anyone re-measuring these profiles must do
# it per RUNTIME. What survives unconditionally: IQ3_M is the only pack that fits 8 GB.
DEPLOYMENT_PROFILES = {
    # Fits an 8 GB VM with swap disabled. Under 2 GB is left for the OS, the index and the
    # embedder, so this is genuinely tight rather than comfortable.
    "8gb": {
        "model_key": "gigachat3.1-10b-a1.8b-iq3",
        "model_file": "GigaChat3.1-10B-A1.8B-bf16.i1-IQ3_M.gguf",
        "n_ctx": 4096,
        "ram_budget_bytes": int(8 * GB),
        "measured_rss_peak_mib": 4275,
        "measured_prefill_tok_s": 13.2,
        "measured_decode_tok_s": 7.7,
        "why": "the only pack that fits 8 GB; pays 2.8x prefill and 1.6x decode for it",
    },
    # 16 GB and up. Better on every axis except file size: faster, better quantisation, and the
    # context to read a long contract in one prompt instead of map-reducing it.
    "16gb": {
        "model_key": "gigachat3.1-10b-a1.8b",
        "model_file": "GigaChat3.1-10B-A1.8B-q4_K_M.gguf",
        "n_ctx": 32768,
        "ram_budget_bytes": int(14 * GB),
        "measured_rss_peak_mib": 8405,
        "measured_prefill_tok_s": 27.0,
        "measured_decode_tok_s": 12.0,
        "why": "2.8x prefill, 1.6x decode and 8x the context; needs 8.4 GB resident",
    },
}

# Below this, the 8 GB profile is the only one that fits. 12 GB is deliberately NOT the boundary:
# the 16 GB profile peaked at 8405 MiB in measurement, and a 12 GB box would be left with ~3.6 GB
# for the OS, the index and the embedder -- the same "genuinely tight" the 8 GB profile already is.
PROFILE_BOUNDARY_BYTES = int(14 * GB)


def profile_for_ram(total_ram_bytes: int | None = None) -> dict:
    """Pick the deployment profile the detected box can actually run.

    Returns the dict plus the key under "profile", so a caller can log which one it chose. Falls
    back to the 8 GB profile when RAM cannot be detected: guessing high would OOM a small box,
    guessing low only costs speed.
    """
    total = total_ram_bytes or detect_total_ram_bytes()
    key = "16gb" if total and total >= PROFILE_BOUNDARY_BYTES else "8gb"
    return {"profile": key, **DEPLOYMENT_PROFILES[key]}
