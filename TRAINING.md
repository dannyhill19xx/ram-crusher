# Training on cheap CPU hardware — problems, ladder of solutions, and what we ran

**Question:** what must be solved to train a full-size model on our box (16 GB RAM, 8-core CPU, no GPU)?
**Short answer:** from-scratch pretraining of a full-size model on one CPU is *physically* impossible — no algorithm closes that gap. But **adapting** a pretrained model (fine-tuning) is feasible, and we demonstrate it here on this box. The binding wall is **memory**; the winning family is **parameter-efficient / memory-efficient fine-tuning**, which is the same virtual-memory/tiering idea RAM Crusher applies to inference — now applied to training.

---

## 1. The three walls (state them honestly)

### 1a. Compute wall — kills from-scratch pretraining outright
A Chinchilla-optimal pretrain of even a ~1 B model is on the order of 10¹⁹–10²⁰ FLOPs; a frontier 7–70 B run is 10²²–10²⁴⁺. This 8-core CPU sustains ~10¹¹–10¹² useful FLOP/s. So:

- 1 B from scratch ≈ 10²⁰ / 10¹¹ ≈ **~10⁹ s ≈ 30+ years**; 7 B ≈ centuries–millennia.

This is arithmetic, not an engineering gap — **no algorithm makes CPU-from-scratch-pretraining of a full-size model tractable.** The honest reframe: **don't pretrain — adapt.** Fine-tuning touches 10³–10⁶× fewer FLOPs (small data, few hundred steps), which *is* within reach.

**"But what if we spawn virtual threads / sub-threads inside the CPU?"** Measured, doesn't help (`spike/threads.py`): matmul throughput on this box saturates at the physical cores (~280–320 GFLOP/s at 4–8 threads) and does **not** increase with more threads — at 16 threads it *collapsed* to 9 GFLOP/s from oversubscription. Virtual threads (Loom/goroutines/async) are a *concurrency* abstraction: they hide **waiting** (I/O-bound work), they do not create **arithmetic**. Training is compute/memory-bound — it doesn't wait, it computes — so `time = FLOPs / (cores·clock·SIMD)` is unchanged by the scheduler. Even at the measured ~300 GFLOP/s ceiling, a 1 B from-scratch run is still ~10 years. Threads can only get you *to* the ceiling, not past it. The genuinely useful role of async/virtual-threads here is **overlap** — prefetch offloaded weights/optimizer state from NVMe *while* the cores compute (keeps them at peak); that is "RAM Crusher for training" (§4), not extra FLOPs. To actually add FLOP/s you must either **reduce the FLOPs needed** (adapt/LoRA/distill — §2) or **add hardware** — which, done as *many cheap nodes cooperating*, is the real form of the "many virtual workers" intuition: **distributed / swarm training** (Petals runs BLOOM-176B across volunteer consumer machines; Hivemind, SWARM parallelism, and DiLoCo do low-communication distributed training). That is mission-aligned (pool cheap boxes) but it is *distributed hardware*, not one CPU doing more.

### 1b. Memory wall — the real, solvable problem for fine-tuning
Naïve full fine-tuning of a 7 B model in fp16/fp32 needs, roughly:

| Item | 7 B cost |
|---|---|
| Weights (fp16) | ~14 GB |
| Gradients (fp16) | ~14 GB |
| Adam optimizer state (m,v, fp32) | ~56 GB |
| Activations (batch-dependent) | GBs more |
| **Total** | **~85–100 GB** ≫ 16 GB |

Optimizer state + gradients + activations — *not the weights* — are the blowup. Every solution below attacks exactly those.

### 1c. Time/bandwidth wall — slow but not fatal for small jobs
CPU decode/train is memory-bandwidth-bound (SPIKE.md). Fine-tuning a *small* model or a *tiny trainable subset* on a *small dataset* for a *few hundred steps* runs in minutes–hours on CPU — we did it below.

---

## 2. The ladder of solutions (what solves the memory wall)

Ordered from "mild" to "extreme," each removing more of the 1b blowup. Cited; the ones we ran on this box are marked ✅.

1. **Adapt, don't pretrain** — transfer-learn from an open pretrained model. Prerequisite for everything else.
2. **Quantize the frozen base** — 4-bit base ⇒ 7 B weights ≈ 3.5 GB. **QLoRA** (Dettmers 2023, arXiv:2305.14314): 4-bit NF4 base + LoRA, fine-tune a 65 B on a single 48 GB GPU; the same math shrinks a 7 B into commodity RAM.
3. ✅ **LoRA / PEFT** (Hu 2021, arXiv:2106.09685) — freeze the base, train low-rank adapters (0.1–1 % of params) ⇒ gradients + optimizer state for MBs, not GBs. **Demonstrated on this CPU** (§3).
4. **Gradient checkpointing** (Chen 2016, arXiv:1604.06174) — recompute activations in backward ⇒ activation memory √-reduced, trading compute for RAM.
5. **8-bit / paged optimizers** (Dettmers 2021, arXiv:2110.02861) — Adam state in 8-bit, and *paged* to CPU/NVMe to survive spikes.
6. **GaLore** (Zhao 2024, arXiv:2403.03507) — project gradients to low rank ⇒ full-parameter training at LoRA-like optimizer memory (pre-train a 7 B on a 24 GB card).
7. ✅ **MeZO — zeroth-order, forward-only** (Malladi 2023, arXiv:2305.17333) — estimate the gradient from two *forward* passes (perturb ±ε, use the loss difference); **no backprop, no gradients, no activation graph** ⇒ *training memory = inference memory*. The extreme answer: if you can *run* the model, you can *tune* it. **Ran on this CPU** (§3d): forward-only training moved accuracy 0.05→0.13 (~2× chance) with zero gradient storage — the mechanism works, though zeroth-order is *slow to converge from scratch*; its documented sweet spot is *few-shot adaptation of a pretrained model*, which is exactly our "adapt not pretrain" regime.
8. **CPU/NVMe offload of optimizer + gradients** — **ZeRO-Offload / ZeRO-Infinity** (Ren 2021 arXiv:2101.06840; Rajbhandari 2021 arXiv:2104.07857). This is **literally RAM Crusher's virtual-memory thesis applied to training**: keep the trainable state on cheap DRAM/NVMe, stream it to compute on demand, never exceed the RAM budget (finding F3). See §4.
9. **Ternary/low-bit training** — **BitNet b1.58** (Ma 2024, arXiv:2402.17764): 1.58-bit weights make both training and inference dramatically cheaper; a research path to models that are cheap to train *by construction*.

**Rule of thumb for our box:** *adapt a 4-bit-quantized small base (0.5–3 B) with LoRA*, gradient-checkpointed, 8-bit optimizer, offloading optimizer state to NVMe if needed. That is a real, runnable recipe — not a fantasy of CPU pretraining.

---

## 3. What we actually ran on this box (experiments)

### 3a. Hybrid SSM+attention trained to solve recall (`spike/hybrid_recall.py`)
The v2 [3a] thesis, trained on CPU in minutes on the associative-recall task that separates fixed-state from attention:

| model (params) | acc@4 | acc@8 | acc@16 | acc@24 |
|---|---|---|---|---|
| SSM (16k) | 0.33 | 0.25 | 0.16 | **0.12** |
| attention (25k) | 1.00 | 1.00 | 1.00 | 0.79 |
| **hybrid (21k)** | 1.00 | 1.00 | 1.00 | **1.00** |

Pure fixed-state SSM degrades as the number of bindings grows (the recall ceiling from "Repeat After Me"). The **hybrid recovers full recall with fewer params than pure attention** — direct, locally-trained evidence for the hybrid recommendation (FEASIBILITY §4, ARCHITECTURE v2).

### 3b. LoRA fine-tuning on CPU (`spike/lora_cpu.py`)
The achievable training path, demonstrated: freeze a model trained on recall, adapt it to a domain shift by training a rank-4 head adapter:

```
base params        : 25,216 (frozen)
LoRA trainable     : 256  (1.02% of the model)
new-task acc BEFORE: 0.00   (frozen base is wrong for the shifted domain)
new-task acc AFTER : 0.99   (adapted by training ~1% of params, on CPU)
```

Training ~1 % of the parameters is what makes gradient/optimizer memory negligible — the concrete mechanism behind the whole §2 ladder. The same PEFT applies to real models via `transformers`+`peft` (and 4-bit base via `bitsandbytes`/QLoRA).

**Scaled to a REAL model on CPU (`spike/lora_real.py`).** Qwen2.5-0.5B-Instruct (494 M params), `transformers`+`peft`, **0.11 % trainable (540 K params)**, fine-tuned on the 16 GB GPU-less box:

```
BEFORE: "I don't have any specific information about a project called ..."
loss 2.56 -> 0.04 (12 epochs)
AFTER : "The access code is 48213."   (LEARNED)
```

Real-scale parameter-efficient adaptation runs on cheap CPU hardware. Honest finding: an *unseen paraphrase* produced a wrong code ("...78632") — 5 examples overfit the trained phrasings without generalizing the fact; that needs more/diverse data, not more compute. The method (adapt a real pretrained model via ~0.1 % of params on CPU) is validated; data, not hardware, is the next bottleneck.

**Distributed at real scale — DiLoCo on the 494M (`spike/diloco_real.py`).** Two nodes fine-tune LoRA on their own data shard of one *shared frozen* base (memory-safe: no second model copy) and average adapters each round. It visibly converged over 4 sync rounds — base didn't know → `"...123456"` → `"The access code is 48213."` — with only **~16.5 MB of adapter deltas** crossing the wire vs shipping the ~2 GB base. So the swarm×training path (rare-sync distributed adaptation, TRAINING.md §4 / SWARM.md) holds at real scale on CPU. (Real-scale **MeZO** is deferred: forward-only zeroth-order on 494M needs far more forward passes than backprop and is prohibitively slow on CPU; the mechanism is proven at toy scale in §3d.)

### 3d. MeZO forward-only training on CPU (`spike/mezo_cpu.py`)
Trained the toy attention model on recall using **only forward passes** (two per step; the gradient is a scalar directional estimate, and the perturbation `z` is regenerated from a stored seed — so no full-model gradient is ever materialized):

```
params=25,216 | chance=0.062
acc before: 0.05   ->   acc after: 0.13   (no backprop, no gradient storage)
```

The signal is real (≈2× chance, rising) with **training memory equal to inference memory** — proving the extreme path exists on CPU. Honest caveat: zeroth-order is sample-inefficient, so from-scratch it climbs slowly; used as intended (few-shot tuning of a *pretrained* model) it is far more effective. This is the path to *adapt a model too big to backprop* within a 16 GB budget.

### 3c. Inference-side optimization (`spike/kv_quant.py`, see SPIKE.md phase 4)
Not training, but part of "optimize the work": flash-attention is a measured decode-speed win (+14–25 %, no quality cost); KV-quantization is a *memory* lever (2–4× more context/GB) but **not** a speed win on CPU (dequant cost) and q4 KV hurt recall. Both integrated as knobs (flash on by default).

---

## 4. The synthesis: "RAM Crusher for training" (v3 direction)

The memory wall for training (§1b) is the *same shape* as the memory wall for long-context inference: a working set too big for RAM, most of it cold at any instant. RAM Crusher's answer for inference — tier across RAM/NVMe, keep only the hot set, never swap (F3) — is exactly ZeRO-Infinity's answer for training (offload optimizer/gradients to NVMe, stream on demand). So the natural **v3**: extend the [1] tiered store + [2] budget guard to hold *optimizer state and gradients*, giving a single CPU-primary memory manager that serves **both inference and PEFT training** under one never-swap budget. The `MemoryBudget` we already built ([1]) generalizes: `weights + KV + (adapters + optimizer state)` ≤ budget.

**Built + measured (v3 first increment).** `ramcrusher/tiered.py` adds the reusable overlap primitive: a `ShardStore` (byte shards on NVMe) + `prefetch_iter` (a background thread loads the next shard while the consumer computes on the current — the legitimate role of async threads: hide waiting, not create FLOPs). Measured on real NVMe (`spike/overlap.py`, 12×64 MB shards, real reads ~1.8 GB/s, compute balanced to the read time):

```
SERIAL (read then compute) : 0.83 s
OVERLAPPED (prefetch next)  : 0.67 s   -> 1.24x, cores 47% -> 58% busy
```

The overlap is real but *partial*: the theoretical floor is max(io, compute)=0.44 s, and we hit 0.67 s because the shard **read** and the **matmul** both saturate **memory bandwidth** and contend — the same wall from SPIKE.md, now inside the scheduler. The win grows the more I/O-*wait*-bound the offload tier is (slower/remote NVMe, network), where the prefetch thread mostly waits instead of competing for memory bandwidth, and with true async DMA (io_uring/mmap). Either way: offloaded training state need not stall the cores, and the same `prefetch_iter` will serve KV-page offload for inference (v1 native).

---

## 5. Honest limits / next experiments
- We trained **toy** models (≤25 k params). The *mechanisms* (hybrid recall, LoRA adaptation) are validated; scaling to a real 0.5–3 B LoRA fine-tune on CPU needs `transformers`+`peft`+`bitsandbytes` and hours, not minutes — feasible, not yet run here.
- **MeZO forward-only** ran (§3d) and proved the inference-memory training path; the next step is to apply it (and LoRA) to a *real* pretrained 0.5–3 B model via `transformers`+`peft`+`bitsandbytes` — feasible in hours on CPU, not yet run here.
- From-scratch pretraining of a full-size model on CPU remains **out of scope by physics** (§1a); we do not claim otherwise.
