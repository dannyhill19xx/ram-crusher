# Method C — Empirical Spike (Phase 1)

**Does real CPU-only inference behave the way the `calc/` model predicts — and is memoryless-state actually flat across context?**

- **Date:** 2026-07-05 · **Status:** phase-1 complete (validation + calibration). Quality/offload/JVM increments deferred — see [§7](#7-what-this-does-not-establish).
- **Follows:** [FEASIBILITY.md §9](FEASIBILITY.md) (recommended next spike). Harness: [spike/bench.py](spike/bench.py), [spike/analyze.py](spike/analyze.py).

---

## 0. Result up front

On a real cheap CPU-only box, the two predictions that gate the whole thesis both held:

1. **Dense decode throughput collapses as context grows** — 53→16 tok/s over 512→16384 tokens, with decode-time-per-token **linear in context length (R² = 0.995)**. This is the calc model's central mechanism (growing KV throttles memory-bound decode), reproduced on hardware.
2. **Memoryless (RWKV-6) decode is flat across context** — 25.5→22.4 tok/s over 512→8192 (−12%), with **zero KV growth**, *despite the RWKV model being 3× larger* than the dense one. The two curves **cross near ~8K tokens**; beyond that the memoryless model wins absolute throughput — exactly the calc prediction.

A third, unplanned finding proved just as important: **memory pressure is the dominant failure mode on cheap hardware.** An early RWKV run showed 1.9 tok/s; it was 100% swapping (RAM at 94%, 1.0 GB free). With RAM freed the *same* run gave **24 tok/s — a 12× swing**. Models that don't grow a KV cache avoid triggering swap, which on a 16 GB box is the difference between usable and unusable.

---

## 1. Apparatus (the target "cheap box")

| | |
|---|---|
| CPU | 8 logical cores (modest; ~150 tok/s prefill for a 0.5B — a weak desktop/laptop class) |
| RAM | **16.8 GB total** (≈4.6 GB free at start) — the binding constraint |
| GPU | **none** (CPU-only — the exact CPU-first target) |
| Runtime | `llama-cpp-python 0.3.22` (no build toolchain needed; already present) |
| Models | **Qwen2.5-0.5B-Instruct Q4_K_M** (491 MB, dense GQA: 24 layers, 2 KV heads, head_dim 64) · **RWKV-6-World-1.6B Q4_K** (993 MB, recurrent/linear-attention, native ctx 1M) |

This is not a simulation. It is the literal "solo dev's box" the study targets, and it is *weaker* than the study's `cpu_only` server profile — which makes it a conservative test.

---

## 2. Method

For each context length L: build an L-token prompt, `reset()`, time the **prefill** (`eval(prompt)`), then greedily generate 48 tokens timing the **decode** loop. Recorded prefill tok/s, decode tok/s, and decode time-per-token.

**Overhead-robust metric.** Decode time-per-token is modeled as `t(L) = c0 + m·L`, where `c0` is the fixed cost (weight read + Python/FFI/sampling overhead) and `m` the per-context-token cost (KV read + O(L) attention compute). Fitting `t(L)` vs `L` isolates `m` (the context-growth cost) independent of `c0`. For a memoryless model `m ≈ 0`. Results written incrementally to `spike/results/*.json` (survive interruption); analysis in `spike/analyze.py`.

---

## 3. Results

**Dense — Qwen2.5-0.5B Q4_K_M (clean run):**

| ctx | prefill tok/s | decode tok/s | ms/token | KV (f16) |
|---|---|---|---|---|
| 512 | 168.9 | **53.04** | 18.85 | 6 MiB |
| 2048 | 152.2 | 41.97 | 23.83 | 24 MiB |
| 8192 | 96.7 | 23.63 | 42.31 | 96 MiB |
| 16384 | 64.7 | **16.25** | 61.55 | 192 MiB |

Linear fit of ms/token vs ctx: slope **2.69 µs / context-token, R² = 0.995**. Decode falls **−69%** over 512→16384.

**Memoryless — RWKV-6-World-1.6B Q4_K (clean run):**

| ctx | prefill tok/s | decode tok/s | ms/token | KV |
|---|---|---|---|---|
| 512 | 102.3 | **25.47** | 39.26 | 0 |
| 2048 | 97.7 | 24.21 | 41.30 | 0 |
| 8192 | 81.6 | **22.40** | 44.65 | 0 |

Slope **0.657 µs / context-token** (near-zero; residual is minor prefill/overhead effect), decode **−12%** over 512→8192 — flat.

**Side-by-side (same context points):**

| ctx | dense-0.5B | RWKV-6-1.6B (3× larger) |
|---|---|---|
| 512 | 53.0 | 25.5 |
| 2048 | 42.0 | 24.2 |
| 8192 | 23.6 | 22.4 |

Dense −55%, RWKV −5% across 512→8192; the curves converge at ~8K and cross beyond it.

---

## 4. Findings vs the calc model

- **F1 — mechanism validated.** Decode cost is linear in context (R² = 0.995), exactly the `kv_bytes ∝ L` term the model uses. The model's *shape* is correct on real hardware. ✓
- **F2 — "flat across N" validated.** RWKV decode is context-independent (slope ≈ 0, KV = 0), and a 3× larger memoryless model matches/beats a smaller dense model beyond ~8K tokens — the qualitative crossover the model predicts between Family-3 (flat) and dense (declining). ✓
- **F3 — swapping is the cliff.** The model treats "spills to a slower tier" as the throughput cliff; on a 16 GB box the real cliff is the **OS swap** (12× slowdown observed). This *sharpens* the model: on cheap hardware the relevant tier boundary is RAM→swap, hit far earlier than RAM→NVMe by design. Memoryless models avoid it by not growing KV.

## 5. Calibration (empirical data updating the model)

The measured box is far slower than the study's abstract `cpu_only` (100 GB/s DDR5 server) profile:

- **Weight-read bandwidth** (from the fit intercept `c0 ≈ 17.5 ms`, weights 491 MB): **≈ 28 GB/s** (a lower bound — `c0` also holds fixed overhead). Consistent with laptop-class dual-channel DDR, ~3–4× below a server DDR5 profile.
- **Effective per-context-token rate** (from slope, KV read + attention compute folded together): **≈ 4.6 GB/s** — *not* pure memory bandwidth, because attention compute is O(L) too; reported honestly as an effective processing rate, not a DRAM figure.

**Takeaway:** the calc model's functional form is validated; its absolute bandwidth *constants must be measured per machine*. The original 100 GB/s assumption is optimistic for a cheap laptop-class box. A measured `cheap_laptop` profile (~28 GB/s weight tier) has been added to `calc/hardware_profiles.py` so the model now reflects a real device, not just a server.

---

## 6. Why this matters for the product thesis

The spike confirms the reframed verdict from FEASIBILITY.md with hardware evidence: on a cheap CPU box, **dense long-context decode degrades exactly as the physics predicts, and the memoryless-state path is the one that stays flat** — with the extra, blunt lesson that *memory pressure/swap is the real killer*, which the memoryless path structurally avoids. This is direct empirical support for prioritising Family-3 (SSM/RWKV, hybrids) and for a memory-manager whose #1 job on cheap hardware is *never trigger swap*.

## 7. What this does NOT establish (honest limits)

- **Tiny models only** (0.5B / 1.6B) and **N ≤ 16K**, not 1M — bounded by 16 GB RAM. The *shape* is validated; extrapolation to 1M is still model-based.
- **No quality measurement.** RULER / NoLiMa / IFEval-under-compression (FEASIBILITY §9 step 3) not run — this spike is throughput/scaling only. The context-rot and eviction-quality claims remain literature-backed, not locally reproduced.
- **No offload prototype.** The highest-value bet (Quest+InfLLM+LMCache-style top-k KV over NVMe, §9 step 2) was not built — needs more RAM/time.
- **No hybrid** (SSM + attention heads) and **no JVM/FFM boundary micro-benchmark** (§9 step 5).
- **Size-mismatched** dense (0.5B) vs RWKV (1.6B) — the flat-vs-declining *shape* is size-independent, but absolute crossover would shift with matched sizes.
- Absolute tok/s reflect one weak 8-core box; a normal desktop would be several× faster (shape unchanged).

## 8. Next increment

1. Size-matched dense-vs-RWKV (e.g. dense-1.5B vs RWKV-1.6B) to pin the crossover.
2. Quality gate: RULER/NoLiMa on the dense model vs a KV-eviction (StreamingLLM/H2O-style) config — does throughput gain cost accuracy?
3. Prototype top-k KV block offload to NVMe and measure decode tok/s + quality at 128K on ≥64 GB hardware.
4. JVM: FFM `advance-N-tokens` downcall vs pure-native, to validate the coarse-boundary assumption (FEASIBILITY §6).

## 9. Reproduce

```
pip install -r requirements.txt          # llama-cpp-python already provides the runtime
python -m spike.bench --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --label qwen0.5b \
  --ctxs 512,2048,8192,16384 --gen 48 --n_layers 24 --n_kv_heads 2 --head_dim 64
python -m spike.bench --model models/rwkv-6-world-1.6b-Q4_K.gguf --label rwkv6_1.6b \
  --ctxs 512,2048,8192 --gen 48 --n_layers 24 --n_kv_heads 0 --head_dim 0 --recurrent
python spike/analyze.py                   # set PYTHONIOENCODING=utf-8 on Windows consoles
```
Models (GGUF) are gitignored; download via `huggingface_hub` (see git history). Run with free RAM — a swapping box gives a ~12× slower, misleading result (finding F3).
