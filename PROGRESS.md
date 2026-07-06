# RAM Crusher — Progress & Evidence

*A research prototype for making long, useful LLM context affordable on cheap, GPU-less hardware — and for pooling cheap machines into a swarm that rivals a single big one. Every claim below is measured on real hardware (a 16 GB, GPU-less box) or grounded in physics + cited research. 124 tests green. Private repo: `github.com/dannyhill19xx/ram-crusher`.*

---

## 1. The problem & the honest verdict

Long-context LLM work fails for two independent reasons: **capacity** (the KV cache grows past RAM) and **context rot** (quality sags even when the context fits). Our thesis: attack both with *relevance* — don't keep everything hot; keep what matters. Not "faster tokens" — **more useful context per gigabyte**.

**Verdict (from the feasibility study, [FEASIBILITY.md](FEASIBILITY.md)):** fitting huge context on a cheap box is *solved* for batch work; **interactive, high-quality long context on a cheap CPU is the real gap — and the opportunity.** The "virtual memory for LLM" metaphor is already taken (vLLM PagedAttention, MemGPT); the defensible wedge is **CPU-primary / GPU-optional, single-node, KV/token-aware**, tuned for **memory bandwidth, not FLOPs**.

## 2. The architecture — one principle, four layers

Three research families composed as four layers ([ARCHITECTURE.md](ARCHITECTURE.md)):

```
[3b] Semantic store   corpus -> chunks -> retrieval      (the long-term "disk")
[3a] Compute core     hybrid SSM + thin attention        (cheap flat-speed flow)
[2]  Relevance policy  which units to keep hot / budget  (query-aware selection)
[1]  Tiered store      RAM<->NVMe, reuse, never-swap      (virtual memory)
```

**One principle — "move fewer bytes, keep the hot set local, never exceed the budget" — validated on all four tiers** (VRAM→RAM→NVMe→network) *and* extended to training.

## 3. Evidence (all measured)

### Physics / model ([calc/](calc/), 20 tests)
- Decode is **memory-bound**: tok/s ≈ bandwidth / bytes-moved-per-token. The model computes KV size, tier placement, and the tok/s ceiling per (model, hardware, N, sparsity).
- **Validated to 9.5× scale** (0.5B→3B→7B, real GGUFs): decode tok/s scales ≈ inversely with weight bytes (47.7 → 16.4 → 6.75 tok/s); effective bandwidth consistent (23 / 34 / 32 GB/s). The 7B/70B extrapolations rest on an empirically-confirmed law.

### Inference on a cheap CPU ([SPIKE.md](SPIKE.md))
- **Dense decode collapses with context** (53→16 tok/s, 512→16384; time-per-token linear, R²=0.995). **Memoryless (RWKV) stays flat** (~24 tok/s) — but its **recall collapses** (NIAH 0% at ≥4K) where dense holds 100%. → the speed↔recall tradeoff, measured; the answer is a **hybrid** (trained to 100% recall on associative-recall at toy scale).
- **Swap is the real cliff** on cheap hardware: an accidental swap made a run 12× slower (1.9 vs 24 tok/s). Memoryless models avoid triggering it.
- **flash-attention: +14–25% decode, no quality cost** (default on). **KV-quantization is a memory knob, not speed** on CPU (dequant cost > bandwidth saving; q4-KV hurt recall).
- **Query-aware KV-page selection** (Quest/InfLLM prototype, [kvpages.py](ramcrusher/kvpages.py)): full-attention quality (cos **1.000**) touching **1/32 of tokens / 16× fewer bytes**; naive recent/random selection misses (cos ~0.3). Works over **disk-offloaded** pages.
- **The system, end-to-end:** a corpus **122× (0.5B) / 74× (7B)** the working window answered **correctly, no swap**. RAG-through-engine needle recall **100%** at up to 113× compression (vs raw model 0% at ≥4K).
- **Quality under compression (the honest map, on the 7B):** aggregation & multi-hop work; multi-fact recall is **budget-bound** (100% at generous k, 67%+confabulation at tight k); instruction-following works **once the chat template is used** (a bug we found and fixed). The genuine limit: too-tight a budget drops/​confuses multi-fact answers — enforce enough budget for the query's fact count.

### Distributed swarm ([SWARM.md](SWARM.md))
The only honest way to add real FLOP/s beyond one box — pool cheap nodes:
- **Placement:** consistent-hash ring, ~1/N keys rehomed under churn.
- **Transport:** real HTTP peers + fan-out; a **multi-process demo** answers over real TCP.
- **Resilience:** shard replication + re-routing — R=2 survives a node death (tested; a chaos demo kills a replica mid-run and still answers correctly).
- **Trust:** HMAC-signed content rejects forgeries; **spot-check probes + reputation** derate a lying peer and down-weight its content.
- **Confidentiality (TLS):** the peer transport can run over **TLS** (`PeerServer(tls=…)` ssl-wraps the socket, ephemeral openssl self-signed cert; `DistributedStore(cafile=…)` verifies) — tested: https served, a plaintext client is rejected, and TLS composes with the HMAC integrity. Adds encryption-in-transit to the swarm; **NAT traversal (needs 2 real hosts) and Sybil-resistance remain open**.
- **Network-aware selection:** relevance-per-RTT (fetch only what's worth the round-trip).
- **Distributed training (DiLoCo):** rare sync matched frequent-sync accuracy at **25× less communication**; real 494M converged with only **~16.5 MB** of adapter deltas crossing the wire vs a 2 GB base.

### Training on cheap hardware ([TRAINING.md](TRAINING.md))
- From-scratch full-size training is **impossible by physics** (~years on one CPU; measured ~300 GFLOP/s ceiling). **Virtual threads / containers / batching don't add FLOP/s** — they only reach the ceiling (measured: throughput saturates at physical cores).
- The achievable path is **adaptation**: **real 0.5B LoRA on CPU** (0.11% trainable, loss 2.56→0.04, learned a new fact); **MeZO forward-only** training (no gradients → training memory = inference memory).
- **v2 [3a] hybrid — MQAR** ([hybrid_mqar.py](spike/hybrid_mqar.py)): on multi-query associative recall a 4-layer SSM stack sits at chance (0.03); swapping **one** layer to attention (the hybrid) → **perfect recall (1.0) across 8–48 pairs** at ~one attention layer's cost (28 ms vs 24 ms) — a little attention recovers the recall a fixed-state stack can't (controlled 1-layer contrast). Honest: the 4-layer attention-only baseline didn't converge in this toy (optimization artifact, not attention failing), so no "hybrid > attention" claim; toy scale, single seed.
- Synthesis: **"RAM Crusher for training"** — tier optimizer state to NVMe with prefetch overlap (measured), and DiLoCo across nodes.

### Native core & delivery layer ([native/](native/), [jvm/](jvm/))
- **Query-aware paged-attention kernel ported to C** ([ramcrusher_kv.c](native/ramcrusher_kv.c)): the validated `kvpages` top-k selection, built to a shared lib with `zig cc` and **parity-tested against the Python reference** (`tests/test_native_kv.py` — same pages, same attention, atol 1e-2).
- **The native kernel drives a REAL model — selection quality verified** ([sparse_attn.py](ramcrusher/sparse_attn.py), [docs](docs/real-model-sparse-kv.md)). Patching Qwen2.5-0.5B's (real weights) decode attention so the C kernel selects KV pages every step: query-aware **Quest** (top-k + sink + recent) reproduces the dense model's next-token decisions — **100% top-1 argmax agreement, KL≈0** — and recalls the correct needle, selecting only **9.7–24.7% of KV pages**; a budget-matched **StreamingLLM** control (no query-aware middle) diverges at depth 0.15 (top-1 33%, KL 1.96), isolating query-awareness as the mechanism. Adversarially checked (metric audit + claim-skeptic + independent fresh reproduction).
- **The selection runs IN-GRAPH inside llama.cpp, with maintained bounds** ([llamacpp-sparse-kv.patch](native/llamacpp-sparse-kv.patch), [README](native/llamacpp-sparse-kv.README.md)). A `ggml_custom_4d(q,k,v,kq_mask)` op in `build_attn_mha` does select-then-gather at decode; the patched `llama-cli` (built from source with `zig`) **reproduces the dense needle answer (`91473`) at k=.10/.25 on the real Qwen2.5-0.5B GGUF**, each query head attending **~10.7%** of positions; unsupported cases (quantized KV, ALiBi, flash…) fall back to dense (audited + guarded). **Maintained per-page bounds** (fold new tokens O(1)/token vs rescanning all K) cut the op's **KV bytes moved from 68.9% → 29.0% of dense** at k=.10, bit-identical selection to rescan. Three adversarial audits corrected real bugs (silent-garbage on quantized/ALiBi → gated; stale bounds under context-shift → maintain opt-in, rescan default always-correct; per-layer scale) and forced a **GQA-honest metric**: dense reads KV once per KV head, so the honest cost is the *union* of a query group's selections — **18.9%** at k=.10 (GQA dilutes ~1.8×). **Scales to 3B and 7B** (same patch, zig-built `llama-cli`): the op preserves the dense answer `91473` at 0.5B/3B/7B with a consistent ~11% selectivity / ~30% bytes-moved profile — not a small-model artifact. **Honest:** logical read-counts (not DRAM), single-threaded scalar (no wall-clock win), RAM not reduced, single greedy needle per model.
- **Generational "GC for the context"** ([gc_collector.py](ramcrusher/gc_collector.py), [docs](docs/gc-collector.md)) — reframes [1]+[2]+[3b] as a generational collector: recent+sink hard-resident, high-liveness (H2O attention) pages survive by being evicted last, cold pages tier to NVMe and are **recalled on demand** (reversible — a wrong liveness estimate is a quality dip, not a crash), all under the never-swap budget. On real Qwen2.5-0.5B attention the **never-swap cap held on every layer**, and value is **head-dependent** (measured, honest): on retrieval heads query-aware collection recovers distant pages (layer 23: sink+recent-only 0.875 → collector 0.962, +0.088, **0 recalls** = clean generational split), on local/recency heads it only adds churn. "Budget" is a *logical* resident-page cap, not measured RSS; not wired into a decode loop. **Per-head gating** ([head_gate.py](ramcrusher/head_gate.py)) makes it selective: a cheap online signal (attention mass outside the sink+recent window) decides retrieval-vs-local per head; a gated policy ties/beats collector-everywhere fidelity (0.976 vs 0.969 across 70 heads) at ~half the evict/recall events by skipping the local heads it would only churn. (Gate↔gain correlation is a moderate r=+0.42 pooled — honestly not the +0.93 a single GQA layer suggests.)
- **MEASURED process-RSS bounding** ([kv_offload_rss.py](spike/kv_offload_rss.py)) — closing the recurring "logical cap, not measured RAM" gap: with an **absolute** budget (160 MB), psutil process RSS held **constant (~192 MB, ±1 MB) as the on-disk KV grew 1→2→3 GB** — the working set is context-independent (measured). Honest (audit-corrected: a fractional-budget "flat" claim was *refuted* and replaced): at <RAM sizes the evicted shards sit in reclaimable OS **page cache** (clean, dropped without swap — the F3 file-backed-vs-anonymous distinction), so this measures the *process working set* is bounded, not that data left physical RAM; a >RAM run wasn't done, so swap-avoidance at >RAM is the extrapolation. **Phase 2 remaining:** in-graph cold-page eviction in llama.cpp (madvise/DiscardVirtualMemory) so the disk-backed KV bounds RSS during a real decode.
- **`@ContextStore` + Panama FFM runs end-to-end on JDK 26.** The SDK doesn't just compile — `Example` ingests a corpus and gets the answer back **from native code** over FFM (`rc_open→rc_ingest→rc_answer`, observed `48213`). The native core driven here is a *stub* (trivial retrieval) proving the JVM↔native round-trip; the real core swaps in the parity-tested kernel + a llama.cpp model.

## 4. Honest limits (what is NOT done)

- **Maturity: TRL ~3–4** (proof-of-concept / component validation) — *not* a shippable product.
- **Systems win: mechanism built + accounted, not yet end-to-end.** The KV-offload path ([kv_offload.py](ramcrusher/kv_offload.py)) puts cold pages on a NVMe store, keeps bounds + sink/recent resident, and loads only the query-selected pages: measured **1.95%** store read/step and **1.27%** steady RAM at a 128K-token context (parity-tested paging; the selected cold pages measurably improve per-head fidelity, +0.12 mean cos). BUT: it's a KV-attention-layer benchmark, **not wired into a model's decode loop**; residency is a small *fraction* (not O(1) — bounds grow linearly with context); no run exceeded RAM, so **"no swap" is projected**. **Maintained bounds are fused into the in-graph op** (KV bytes moved 68.9%→29.0% of dense at k=.10, GQA-honest), and the **KV cache is now disk-backed** (`RC_KV_DISK` → writable mmap'd file; model correct with KV on disk, full stack co-runs). What's still NOT shown: a *measured* bounded-RAM >RAM run — the file-backing gives the structural "reclaim-to-file-not-swap" property, but without explicit cold-page eviction + a >RAM run, RSS isn't actually bounded here; plus a **vectorized kernel** (op is single-threaded scalar → no wall-clock win).
- **Hybrid** proven at toy scale only; **3B/7B LoRA** not run (needs HF weights + RAM beyond 16 GB); **MeZO** at real scale is prohibitively slow on CPU.
- **JVM SDK runs against a *stub* native core**, not the real engine: the FFM round-trip is proven end-to-end, but `rc_answer` does trivial retrieval, not paged-KV decode over a model.
- **Swarm:** WAN/TLS/NAT and **Sybil-resistance** are unsolved (open research); trust is reactive.
- No users, no head-to-head prod benchmark vs vLLM/LMCache, no GTM.

## 5. Maturity & roadmap (TRL 4 → 7)

1. **Native v1 hot path** — built + fused end-to-end: the top-k selection runs **in-graph in llama.cpp** with **maintained O(1)/token bounds** (KV bytes moved 29.0% of dense at k=.10, GQA-honest), the **KV cache is disk-backed** (`RC_KV_DISK` → writable mmap'd file; the model generates correctly with KV on disk, and the full stack disk+sparse+maintained co-runs → `91473`), and the standalone **NVMe offload store** (`ramcrusher/kv_offload.py`) loads only selected pages. All in `native/llamacpp-sparse-kv.patch`. Remaining to *measure* the capacity win: **explicit cold-page eviction** (`madvise`/`DiscardVirtualMemory`) + an actual **>RAM run** (the disk-backing gives the structural property — file-backed pages reclaim to the file, not swap — but RSS isn't bounded without eviction), a **vectorized/parallel kernel** (op is single-threaded scalar → no wall-clock win yet), and hardening the maintain path against context-shift/defrag.
2. **Quality at scale** — RULER/NoLiMa/agentic evals on 7B+ through the engine; ship the "rot-aware" budget controller.
3. **Hybrid core** — SSM + retrieval heads at real scale to close the speed↔recall tradeoff.
4. **Swarm hardening** — TLS/NAT, Sybil-resistance, a real 2-machine deployment.
5. **JVM SDK over the native core** — end-to-end `@ContextStore` on real hardware; then other-language bindings.

## 6. Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q                 # 124 tests
(cd native && sh build.sh)          # build the C kernel + core (needs `zig`)
PYTHONIOENCODING=utf-8 python -m spike.real_model_sparse_kv   # native kernel drives a real model (needs the HF 0.5B)
pip install cmake ninja && ZIG=$(command -v zig) LLAMA_CPP=/path/to/llama.cpp sh native/build_llamacpp.sh  # build llama.cpp from source with zig
python -m calc.cli                  # feasibility model + roofline figures
# demos need a GGUF (see README): python -m ramcrusher.cli ; python -m spike.quality_eval <model>
```

Full doc set: [README](README.md) · [FEASIBILITY](FEASIBILITY.md) · [ARCHITECTURE](ARCHITECTURE.md) · [SPIKE](SPIKE.md) · [TRAINING](TRAINING.md) · [SWARM](SWARM.md).
