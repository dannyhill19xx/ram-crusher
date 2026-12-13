# RAM Crusher

**Answer questions over a corpus far larger than your RAM and context window, on a cheap machine with no GPU, without swapping.**

Measured on a 16 GB CPU-only box:

- **A ~227k-token corpus answered correctly through a ~1.8k-token window** (122x), with no swap.
- **Needle-in-a-haystack retrieval through the engine: 100%.**
- **21 GB of KV state held at 1.04 GB resident memory**, beyond physical RAM.
- Dense decode falls from 53 to 16 tokens per second as context grows (linear, R² = 0.995), which is the wall this project works around.

RAM Crusher is a research prototype and a feasibility study: a quantitative model, hardware measurements, a layered implementation, and a written verdict on what is and is not new. The verdict is in [Status & honesty](#status--honesty). This engine also powers the AI part of [Core CRM](https://github.com/dannyhill19xx/corecrm).

## The idea in one picture

Three algorithmic families composed as **four layers** (contract: [ARCHITECTURE.md](ARCHITECTURE.md)):

```
[3b] Semantic store   corpus -> chunks -> retrieval        (the long-term "disk")
[3a] Compute core     hybrid SSM + thin attention          (cheap flat-speed flow)
[2]  Relevance/policy  which units to keep hot per budget  (query-aware selection)
[1]  Tiered store      RAM<->NVMe, reuse, never-swap guard  (virtual memory)
```

The app "sees" a 500 GB context; the hot path holds only a bounded working set + an O(1) state + a retrievable disk — delivering "context ≫ RAM" *honestly*, not by paging one giant KV cache to SSD (which the study disproves).

## What the evidence says (measured on a real 16 GB, GPU-less box)

- **The bandwidth wall is real and quantified** ([calc/](calc/), 20 tests): decode tok/s ∝ 1/bytes-moved; dense KV growth throttles decode, memoryless state stays flat.
- **On hardware** ([SPIKE.md](SPIKE.md)): dense decode falls 53→16 tok/s as context grows (linear, R²=0.995); RWKV (memoryless) is flat but its recall collapses; **RAM Crusher answers a ~227k-token corpus through a ~1.8k-token window (122×), correct, no swap**; RAG-through-engine NIAH = 100%. Flash-attention is a clean speed win; KV-quant is a memory (not speed) knob on CPU.
- **The hybrid thesis, trained locally** ([TRAINING.md](TRAINING.md)): a tiny SSM+attention hybrid hits 100% associative-recall at every length, beating pure attention; LoRA adapts a frozen model via ~1% of params (0.00→0.99); MeZO trains forward-only (memory = inference).
- **Training reality, honestly**: full-size *from-scratch* training on one CPU is impossible by physics (measured ~300 GFLOP/s ceiling ⇒ ~years); the achievable path is *adaptation* (LoRA/QLoRA/MeZO) + tiered offload with prefetch overlap ("RAM Crusher for training").

## Repository map

| Path | What |
|---|---|
| [FEASIBILITY.md](FEASIBILITY.md) | Decision-grade feasibility study (Go/No-Go per regime, 87 cited sources) |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Four-layer engineering contract + build order MVP→v1→v2 |
| [SPIKE.md](SPIKE.md) | On-hardware measurements (speed, quality, flash/KV-quant) |
| [TRAINING.md](TRAINING.md) | CPU-training walls + solution ladder + "RAM Crusher for training" |
| [SWARM.md](SWARM.md) | Distributed "swarm of RAM Crushers" design — the only honest way to add FLOP/s |
| `calc/` | Quantitative bandwidth/memory model + roofline (the empirical anchor) |
| `ramcrusher/` | The system: store, budget, window, policy, engine, session, tiered offload, swarm (ring + HTTP transport) |
| `spike/` | Experiments: bench, NIAH, RAG eval, KV-quant, hybrid training, LoRA, MeZO, threads, overlap |
| `research/` | verified deep-research notes (families, context-rot, competitive, JVM, Soviet lineage, swarm trust/integrity/WAN) + SOURCES.md |
| `jvm/`, `native/` | JVM SDK skeleton (`@ContextStore` + Panama FFM over `libramcrusher`) + the coarse extern-C boundary — the delivery layer (design; needs JDK 22+ / native core) |

## Quickstart

```bash
pip install -r requirements.txt          # core: matplotlib, pytest
python -m pytest -q                       # 53 tests
python -m calc.cli                        # feasibility model table + roofline figures

# Live demo needs a GGUF model + runtime (not committed):
pip install llama-cpp-python huggingface_hub
python -c "from huggingface_hub import hf_hub_download as d; d('Qwen/Qwen2.5-0.5B-Instruct-GGUF','qwen2.5-0.5b-instruct-q4_k_m.gguf',local_dir='models')"
python -m ramcrusher.cli                  # answer a 200k-token corpus through a ~2k window, no swap

# Training experiments additionally need: pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Progress synthesis:** [PROGRESS.md](PROGRESS.md) — the whole journey with every measured number, honest limits, and the TRL 4→7 roadmap.

## Status & honesty

> **Honest verdict — UPDATED 2026-07-10 (see [docs/POSITIONING-AND-FOCUS.md](docs/POSITIONING-AND-FOCUS.md)):** a skeptical prior-art review found **no novel systems-research wedge** — every ingredient is prior art (Quest/InfLLM selection, InfiniGen prefetch, KVSwap/KVDrive/LMCache offload, llama.cpp mmap reclaim-to-file), and **KVSwap** (arXiv 2511.11907, Nov 2025) independently built essentially the whole architecture. What *is* defensible is the **product/data moat**: a self-hosted **Russian long-context RAG vertical** a competitor can't clone from a paper. Focus is now: **KEEP** the RAG product (`service/`) + the native KV core *rescoped as a fast-follower engine* (gated on one make-or-break >RAM real-model interactive no-swap measurement, which does not yet exist); **SHELVE** swarm, CPU-training, and the JVM SDK. The residency mechanism *is* measured at true >physical-RAM now (21 GB KV @ 1.04 GB RSS, `spike/over_ram_kv.py`) — but that is the *capacity* property, not the unproven *interactive-and-cheap-at->RAM* headline.

Research prototype (53 tests green). The `calc` model, the `ramcrusher` MVP + query-aware policy [2], and the tiered-offload overlap primitive are built and tested; **v1's KV-page offload over NVMe and the JVM/Panama layer are native-core work not yet done**; v2's hybrid is demonstrated only at toy scale; full-size from-scratch CPU training is out of scope by physics. Numbers come from one modest box — the *shapes* generalize, the *constants* are per-machine.

*Built with a feasibility → spike → design → implement workflow; planning artifacts under `docs/superpowers/`.*
