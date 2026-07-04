# RAM Crusher — Feasibility Study Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a decision-grade feasibility study (`FEASIBILITY.md` + runnable `calc/` model + cited `SOURCES.md`) that answers whether CPU-first long-context LLM inference on cheap hardware is viable, and which of three algorithmic families best delivers it.

**Architecture:** A quantitative bandwidth/memory model (Python, TDD) is the empirical anchor — it computes KV size, bytes-moved-per-token, and tok/s ceilings across the VRAM→RAM→NVMe hierarchy for CPU vs GPU, per regime (batch/interactive) and per family (KV-tiering / sparse-eviction / memoryless-state). Deep-research workstreams (fanned out, then adversarially verified) supply the frontier map, Soviet theoretical lineage, context-rot quality axis, competitive/market analysis, and JVM assessment. A synthesis phase integrates model numbers + verified research into the report with a Go/No-Go verdict per regime.

**Tech Stack:** Python 3.11+ (stdlib + `matplotlib` for roofline plots), `pytest` for the model tests, Markdown for report/sources. No GPU/model runtime in this phase (that is the method-C follow-up spike).

**Source of truth (spec):** [docs/superpowers/specs/2026-07-04-ram-crusher-feasibility-design.md](../specs/2026-07-04-ram-crusher-feasibility-design.md)

---

## File Structure

```
calc/
  __init__.py
  ram_crusher_model.py     # core: ModelProfile, kv_cache_bytes, bytes-per-step, tok/s ceilings, tier placement
  model_profiles.py        # library of LLM profiles: dense (7B/70B), MoE, SSM/RWKV — GQA-aware
  hardware_profiles.py     # Tier/HardwareProfile: consumer-GPU, CPU-only, unified-memory (bandwidth+capacity)
  scenarios.py             # naive / sparse(s) / streaming; regime batch vs interactive; report rows
  roofline.py              # generate tok/s-vs-N and roofline figures -> figures/
  cli.py                   # run everything, print tables, write figures/*.png
tests/
  test_ram_crusher_model.py
  test_model_profiles.py
  test_hardware_profiles.py
  test_scenarios.py
research/                  # intermediate cited notes, one per workstream (feed synthesis)
  01-families.md
  02-soviet-lineage.md
  03-context-rot.md
  04-competitive-market.md
  05-jvm-panama.md
figures/                   # generated plots (gitignored except final embedded copies)
FEASIBILITY.md             # main report
SOURCES.md                 # annotated, deduplicated citations
requirements.txt
pytest.ini
.gitignore
```

**Decomposition rationale:** the model is split by responsibility — pure math (`ram_crusher_model`), data (`*_profiles`), scenario orchestration (`scenarios`), presentation (`roofline`/`cli`). Each is independently testable. Research notes are one-file-per-workstream so they can be produced in parallel and verified independently.

---

## Phase 0 — Environment & Scaffolding

### Task 0: Project scaffolding

**Files:**
- Create: `requirements.txt`, `pytest.ini`, `.gitignore`, `calc/__init__.py`

- [ ] **Step 1: Verify Python + pip available**

Run: `python --version && python -m pip --version`
Expected: Python 3.11+ and pip present. If `python` missing, try `python3`.

- [ ] **Step 2: Write `requirements.txt`**

```
matplotlib>=3.8
pytest>=8.0
```

- [ ] **Step 3: Write `pytest.ini`**

```ini
[pytest]
testpaths = tests
python_files = test_*.py
addopts = -q
```

- [ ] **Step 4: Write `.gitignore`**

```
__pycache__/
*.pyc
.venv/
figures/*.png
!figures/.gitkeep
```

- [ ] **Step 5: Create empty package + figures placeholder**

Create empty `calc/__init__.py` and `figures/.gitkeep` (empty file).

- [ ] **Step 6: Install deps**

Run: `python -m pip install -r requirements.txt`
Expected: matplotlib + pytest install successfully.

- [ ] **Step 7: Commit**

```bash
git add requirements.txt pytest.ini .gitignore calc/__init__.py figures/.gitkeep
git commit -m "chore: scaffold calc package and test config"
```

---

## Phase 1 — Quantitative Model (`calc/`, TDD) — the empirical anchor

> Model assumption (documented in code): single-stream LLM **decode is memory-bound**. The tok/s ceiling = tokens produced per step ÷ time to move the required bytes across the memory hierarchy. This is standard for autoregressive decode and is what makes the CPU-vs-GPU and long-N story quantitative. Prefill/compute-bound effects are noted as a caveat, not modeled in phase 1.

### Task 1: Core model — sizes and profiles

**Files:**
- Create: `calc/ram_crusher_model.py`
- Test: `tests/test_ram_crusher_model.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_ram_crusher_model.py
import math
import pytest
from calc.ram_crusher_model import ModelProfile, kv_cache_bytes

def test_kv_cache_bytes_classic_attention():
    # 32 layers, 8 KV heads (GQA), head_dim 128, fp16 (2 bytes)
    m = ModelProfile(name="t", n_layers=32, n_kv_heads=8, head_dim=128,
                     dtype_bytes=2.0, weight_bytes=14e9)
    # 2 * 32 * 8 * 128 * N * 2  == 131072 * N
    assert kv_cache_bytes(m, n_tokens=1) == pytest.approx(131072)
    assert kv_cache_bytes(m, n_tokens=1_000_000) == pytest.approx(131072 * 1_000_000)

def test_kv_cache_scales_with_batch():
    m = ModelProfile(name="t", n_layers=1, n_kv_heads=1, head_dim=1,
                     dtype_bytes=1.0, weight_bytes=1.0)
    assert kv_cache_bytes(m, n_tokens=10, batch=4) == pytest.approx(2 * 10 * 4)

def test_streaming_state_model_does_not_grow_with_n():
    # SSM/RWKV: constant state, no KV growth
    m = ModelProfile(name="ssm", n_layers=24, n_kv_heads=0, head_dim=0,
                     dtype_bytes=2.0, weight_bytes=3e9, kv_state_bytes=8e6)
    assert kv_cache_bytes(m, n_tokens=1_000) == kv_cache_bytes(m, n_tokens=10_000_000)
    assert kv_cache_bytes(m, n_tokens=5_000) == pytest.approx(8e6)

def test_active_weight_bytes_defaults_to_weight_bytes():
    m = ModelProfile(name="dense", n_layers=1, n_kv_heads=1, head_dim=1,
                     dtype_bytes=1.0, weight_bytes=42.0)
    assert m.active_weight_bytes == 42.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_ram_crusher_model.py -q`
Expected: FAIL — `ModuleNotFoundError` / `ImportError: cannot import name 'ModelProfile'`.

- [ ] **Step 3: Implement `ModelProfile` + `kv_cache_bytes`**

```python
# calc/ram_crusher_model.py
"""Quantitative bandwidth/memory model for RAM Crusher feasibility.

Units: bytes, bytes/sec, seconds. Decode is modeled as MEMORY-BOUND:
tok/s ceiling = tokens_per_step / (time to move required bytes per step).
"""
from dataclasses import dataclass, field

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
    kv_state_bytes: float = 0.0         # SSM/RWKV constant per-seq state; 0 -> classic attention

    def __post_init__(self):
        if self.active_weight_bytes is None:
            object.__setattr__(self, "active_weight_bytes", self.weight_bytes)


def kv_cache_bytes(m: ModelProfile, n_tokens: int, batch: int = 1) -> float:
    """Total KV bytes for `batch` sequences of length `n_tokens`."""
    if m.kv_state_bytes > 0:
        return m.kv_state_bytes * batch
    return 2 * m.n_layers * m.n_kv_heads * m.head_dim * n_tokens * m.dtype_bytes * batch
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ram_crusher_model.py -q`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add calc/ram_crusher_model.py tests/test_ram_crusher_model.py
git commit -m "feat(calc): ModelProfile + kv_cache_bytes with GQA/MoE/SSM support"
```

### Task 2: Core model — bytes-per-step and tok/s ceiling

**Files:**
- Modify: `calc/ram_crusher_model.py`
- Test: `tests/test_ram_crusher_model.py`

- [ ] **Step 1: Add failing tests**

```python
# append to tests/test_ram_crusher_model.py
from calc.ram_crusher_model import (bytes_per_step, tokens_per_second, StepBytes)

def _dense():
    # 70B-ish int4: weights 35e9 bytes; 80 layers, 8 kv heads, head_dim 128, int4 kv (0.5)
    return ModelProfile(name="70b-q4", n_layers=80, n_kv_heads=8, head_dim=128,
                        dtype_bytes=0.5, weight_bytes=35e9)

def test_bytes_per_step_serial_components():
    m = _dense()
    sb = bytes_per_step(m, n_tokens=100_000, batch=1, sparsity=1.0)
    assert isinstance(sb, StepBytes)
    assert sb.weight_bytes == pytest.approx(35e9)              # dense reads all weights
    # kv = 2*80*8*128*100000*0.5 = 8.192e9
    assert sb.kv_bytes == pytest.approx(2*80*8*128*100_000*0.5)
    assert sb.tokens == 1

def test_sparsity_reduces_kv_bytes():
    m = _dense()
    full = bytes_per_step(m, n_tokens=100_000, batch=1, sparsity=1.0).kv_bytes
    sparse = bytes_per_step(m, n_tokens=100_000, batch=1, sparsity=0.05).kv_bytes
    assert sparse == pytest.approx(0.05 * full)

def test_batch_amortizes_weights_not_kv():
    m = _dense()
    sb = bytes_per_step(m, n_tokens=1_000, batch=16, sparsity=1.0)
    assert sb.weight_bytes == pytest.approx(35e9)              # weights read once per step
    assert sb.tokens == 16                                     # 16 tokens produced per step
    single = bytes_per_step(m, n_tokens=1_000, batch=1, sparsity=1.0)
    assert sb.kv_bytes == pytest.approx(single.kv_bytes * 16)  # kv scales with batch

def test_tokens_per_second_serial_vs_overlap():
    # weights @ 800 GB/s, kv @ 800 GB/s ; simple check
    m = _dense()
    tps_serial = tokens_per_second(m, n_tokens=100_000, batch=1, sparsity=1.0,
                                   weight_bw=800e9, kv_bw=800e9, overlap=False)
    tps_overlap = tokens_per_second(m, n_tokens=100_000, batch=1, sparsity=1.0,
                                    weight_bw=800e9, kv_bw=800e9, overlap=True)
    assert tps_overlap > tps_serial                            # overlap hides the smaller stream
    assert tps_serial > 0
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_ram_crusher_model.py -q`
Expected: FAIL — `ImportError: cannot import name 'bytes_per_step'`.

- [ ] **Step 3: Implement**

```python
# append to calc/ram_crusher_model.py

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
    if m.kv_state_bytes > 0:
        kv = m.kv_state_bytes * batch
    else:
        kv = sparsity * 2 * m.n_layers * m.n_kv_heads * m.head_dim * n_tokens * m.dtype_bytes * batch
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
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_ram_crusher_model.py -q`
Expected: PASS (all).

- [ ] **Step 5: Commit**

```bash
git add calc/ram_crusher_model.py tests/test_ram_crusher_model.py
git commit -m "feat(calc): bytes-per-step + memory-bound tok/s ceiling (serial/overlap)"
```

### Task 3: Tier placement (where does KV/weights live as N grows)

**Files:**
- Modify: `calc/ram_crusher_model.py`
- Test: `tests/test_ram_crusher_model.py`

- [ ] **Step 1: Add failing tests**

```python
# append to tests/test_ram_crusher_model.py
from calc.ram_crusher_model import Tier, place_in_tiers

def test_place_in_tiers_picks_fastest_that_fits():
    tiers = (Tier("vram", bandwidth=800e9, capacity=24 * GiB),
             Tier("ram",  bandwidth=80e9,  capacity=64 * GiB),
             Tier("nvme", bandwidth=6e9,   capacity=2000 * GiB))
    assert place_in_tiers(10 * GiB, tiers).name == "vram"
    assert place_in_tiers(40 * GiB, tiers).name == "ram"
    assert place_in_tiers(500 * GiB, tiers).name == "nvme"

def test_place_in_tiers_returns_slowest_when_nothing_fits():
    tiers = (Tier("vram", 800e9, 24 * GiB), Tier("nvme", 6e9, 100 * GiB))
    t = place_in_tiers(10_000 * GiB, tiers)
    assert t.name == "nvme"   # spills to slowest; caller flags "does not fit"
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_ram_crusher_model.py -q`
Expected: FAIL — `cannot import name 'Tier'`.

- [ ] **Step 3: Implement**

```python
# append to calc/ram_crusher_model.py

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
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_ram_crusher_model.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add calc/ram_crusher_model.py tests/test_ram_crusher_model.py
git commit -m "feat(calc): tier placement for KV/weights across memory hierarchy"
```

### Task 4: Hardware profiles

**Files:**
- Create: `calc/hardware_profiles.py`
- Test: `tests/test_hardware_profiles.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_hardware_profiles.py
from calc.hardware_profiles import PROFILES, HardwareProfile

def test_profiles_present_and_ordered_fast_to_slow():
    for key in ("consumer_gpu", "cpu_only", "unified_memory"):
        assert key in PROFILES
        hp = PROFILES[key]
        assert isinstance(hp, HardwareProfile)
        bws = [t.bandwidth for t in hp.tiers]
        assert bws == sorted(bws, reverse=True)   # fastest first

def test_cpu_only_has_no_vram_tier():
    hp = PROFILES["cpu_only"]
    assert all("vram" not in t.name for t in hp.tiers)
    assert hp.compute == "cpu"
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_hardware_profiles.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement (numbers are order-of-magnitude; each MUST be footnoted with a source in SOURCES.md during Task 12)**

```python
# calc/hardware_profiles.py
from dataclasses import dataclass
from calc.ram_crusher_model import Tier, GiB, GB


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    compute: str        # "cpu" | "gpu"
    tiers: tuple        # fastest -> slowest


PROFILES = {
    # Single consumer GPU box: 24 GB VRAM ~ 800-1000 GB/s; 64 GB DDR5 ~ 80 GB/s;
    # NVMe Gen4 ~ 6-7 GB/s. PCIe4 x16 ~ 25 GB/s caps VRAM<->RAM transfer.
    "consumer_gpu": HardwareProfile(
        name="Consumer GPU (RTX-4090-class)", compute="gpu",
        tiers=(Tier("vram", 900 * GB, 24 * GiB),
               Tier("ram",  80 * GB,  64 * GiB),
               Tier("nvme", 6 * GB,   2000 * GiB))),
    # CPU-only server: DDR5 multi-channel ~ 80-150 GB/s; big RAM; NVMe.
    "cpu_only": HardwareProfile(
        name="CPU-only server (DDR5)", compute="cpu",
        tiers=(Tier("ram",  100 * GB, 256 * GiB),
               Tier("nvme", 6 * GB,   4000 * GiB))),
    # Apple-Silicon-style unified memory: one pool, high bandwidth, shared CPU/GPU.
    "unified_memory": HardwareProfile(
        name="Unified memory (Apple-Silicon-class)", compute="gpu",
        tiers=(Tier("unified", 400 * GB, 128 * GiB),
               Tier("nvme",    6 * GB,   2000 * GiB))),
}
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_hardware_profiles.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add calc/hardware_profiles.py tests/test_hardware_profiles.py
git commit -m "feat(calc): hardware profiles (consumer GPU / CPU-only / unified memory)"
```

### Task 5: Model profiles library

**Files:**
- Create: `calc/model_profiles.py`
- Test: `tests/test_model_profiles.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_model_profiles.py
from calc.model_profiles import MODELS
from calc.ram_crusher_model import ModelProfile, kv_cache_bytes, GiB

def test_models_present():
    for key in ("dense_7b_q4", "dense_70b_q4", "moe_8x7b_q4", "ssm_3b"):
        assert isinstance(MODELS[key], ModelProfile)

def test_ssm_kv_is_constant():
    m = MODELS["ssm_3b"]
    assert kv_cache_bytes(m, 1_000) == kv_cache_bytes(m, 30_000_000)

def test_moe_active_weights_smaller_than_total():
    m = MODELS["moe_8x7b_q4"]
    assert m.active_weight_bytes < m.weight_bytes
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_model_profiles.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement (architecture numbers footnoted in SOURCES.md during Task 12)**

```python
# calc/model_profiles.py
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
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_model_profiles.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add calc/model_profiles.py tests/test_model_profiles.py
git commit -m "feat(calc): model profiles (dense 7B/70B, MoE, SSM)"
```

### Task 6: Scenario evaluation (family × regime × hardware)

**Files:**
- Create: `calc/scenarios.py`
- Test: `tests/test_scenarios.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_scenarios.py
from calc.scenarios import evaluate, ScenarioResult
from calc.model_profiles import MODELS
from calc.hardware_profiles import PROFILES

def test_evaluate_returns_result_with_bottleneck():
    r = evaluate(model=MODELS["dense_70b_q4"], hw=PROFILES["cpu_only"],
                 n_tokens=1_000_000, batch=1, sparsity=1.0)
    assert isinstance(r, ScenarioResult)
    assert r.tokens_per_second > 0
    assert r.kv_tier_name in ("ram", "nvme")
    assert r.weight_tier_name in ("ram", "nvme")

def test_interactive_usability_flag():
    # interactive threshold: usable if >= ~10 tok/s (documented constant)
    fast = evaluate(MODELS["ssm_3b"], PROFILES["consumer_gpu"], 1_000_000, 1, 1.0)
    assert fast.interactive_usable in (True, False)

def test_sparsity_improves_throughput_for_long_context():
    m, hw = MODELS["dense_70b_q4"], PROFILES["consumer_gpu"]
    full = evaluate(m, hw, 2_000_000, 1, sparsity=1.0).tokens_per_second
    sparse = evaluate(m, hw, 2_000_000, 1, sparsity=0.02).tokens_per_second
    assert sparse > full

def test_ssm_beats_dense_at_huge_context():
    hw = PROFILES["cpu_only"]
    ssm = evaluate(MODELS["ssm_3b"], hw, 30_000_000, 1, 1.0).tokens_per_second
    dense = evaluate(MODELS["dense_70b_q4"], hw, 30_000_000, 1, 1.0).tokens_per_second
    assert ssm > dense   # memoryless state wins the CPU-first / huge-N regime
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_scenarios.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

```python
# calc/scenarios.py
from dataclasses import dataclass
from calc.ram_crusher_model import (ModelProfile, kv_cache_bytes, bytes_per_step,
                                     place_in_tiers, Tier)

INTERACTIVE_MIN_TPS = 10.0   # tok/s below which single-user chat feels unusable (documented)

@dataclass(frozen=True)
class ScenarioResult:
    tokens_per_second: float
    kv_tier_name: str
    weight_tier_name: str
    kv_bytes_total: float
    interactive_usable: bool

def evaluate(model: ModelProfile, hw, n_tokens: int, batch: int = 1,
             sparsity: float = 1.0, overlap: bool = True) -> ScenarioResult:
    """Place weights + KV in the fastest tiers that fit, then compute the
    memory-bound tok/s ceiling using each object's resident tier bandwidth."""
    kv_total = kv_cache_bytes(model, n_tokens, batch)
    w_tier = place_in_tiers(model.active_weight_bytes, hw.tiers)
    kv_tier = place_in_tiers(kv_total, hw.tiers)
    sb = bytes_per_step(model, n_tokens, batch, sparsity)
    t_w = sb.weight_bytes / w_tier.bandwidth
    t_kv = (sb.kv_bytes / kv_tier.bandwidth) if sb.kv_bytes > 0 else 0.0
    t_step = max(t_w, t_kv) if overlap else (t_w + t_kv)
    tps = sb.tokens / t_step if t_step > 0 else float("inf")
    return ScenarioResult(
        tokens_per_second=tps,
        kv_tier_name=kv_tier.name,
        weight_tier_name=w_tier.name,
        kv_bytes_total=kv_total,
        interactive_usable=tps >= INTERACTIVE_MIN_TPS,
    )
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest tests/test_scenarios.py -q`
Expected: PASS (all 4).

- [ ] **Step 5: Commit**

```bash
git add calc/scenarios.py tests/test_scenarios.py
git commit -m "feat(calc): scenario evaluation with tier-aware tok/s + usability flags"
```

### Task 7: Roofline & tok/s-vs-N figures + CLI

**Files:**
- Create: `calc/roofline.py`, `calc/cli.py`

- [ ] **Step 1: Implement `roofline.py`**

```python
# calc/roofline.py
import matplotlib
matplotlib.use("Agg")   # headless
import matplotlib.pyplot as plt
from calc.scenarios import evaluate

def plot_tps_vs_n(model, hw, batch, sparsities, n_values, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in sparsities:
        ys = [evaluate(model, hw, n, batch, s).tokens_per_second for n in n_values]
        ax.loglog(n_values, ys, marker="o", label=f"sparsity={s}")
    ax.axhline(10, ls="--", color="grey", label="interactive floor (10 tok/s)")
    ax.set_xlabel("context length N (tokens)")
    ax.set_ylabel("tok/s ceiling")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
```

- [ ] **Step 2: Implement `cli.py`**

```python
# calc/cli.py
"""Run the feasibility model: print a table across model x hardware x N x regime,
and write roofline figures to figures/."""
from calc.model_profiles import MODELS
from calc.hardware_profiles import PROFILES
from calc.scenarios import evaluate
from calc.roofline import plot_tps_vs_n

N_GRID = [128_000, 1_000_000, 5_000_000, 30_000_000]

def print_table():
    header = f"{'model':14} {'hw':22} {'N':>11} {'kv_tier':8} {'tok/s':>12} {'interactive'}"
    print(header); print("-" * len(header))
    for mk, m in MODELS.items():
        for hk, hw in PROFILES.items():
            for n in N_GRID:
                r = evaluate(m, hw, n, batch=1, sparsity=1.0)
                print(f"{mk:14} {hw.name[:22]:22} {n:>11,} {r.kv_tier_name:8} "
                      f"{r.tokens_per_second:>12,.2f} {r.interactive_usable}")

def make_figures():
    plot_tps_vs_n(MODELS["dense_70b_q4"], PROFILES["consumer_gpu"], batch=1,
                  sparsities=[1.0, 0.1, 0.02], n_values=N_GRID,
                  out_path="figures/dense70b_consumer_gpu.png",
                  title="Dense 70B q4 on consumer GPU: tok/s vs N")
    plot_tps_vs_n(MODELS["ssm_3b"], PROFILES["cpu_only"], batch=1,
                  sparsities=[1.0], n_values=N_GRID,
                  out_path="figures/ssm3b_cpu_only.png",
                  title="SSM 3B on CPU-only: tok/s vs N")

if __name__ == "__main__":
    print_table()
    make_figures()
    print("\nFigures written to figures/")
```

- [ ] **Step 3: Run the CLI end-to-end**

Run: `python -m calc.cli`
Expected: a printed table (tok/s dropping sharply where KV spills to NVMe; SSM flat across N) and two PNGs created in `figures/`. Confirm files exist: `ls figures/*.png`.

- [ ] **Step 4: Sanity-check the numbers by hand**

Verify one row by hand: dense_70b_q4 on cpu_only at N=1M, sparsity=1.0. KV = 2·80·8·128·1e6·0.5 = 8.192e10 B ≈ 76 GiB → spills past 256 GiB? No, fits RAM (256 GiB). t_kv = 8.192e10 / 100e9 ≈ 0.82 s; t_w = 35e9/100e9 = 0.35 s; overlap → t_step ≈ 0.82 s → ~1.2 tok/s. Confirm CLI prints ≈ this. Document any mismatch as a model bug and fix.

- [ ] **Step 5: Commit**

```bash
git add calc/roofline.py calc/cli.py
git commit -m "feat(calc): roofline figures + CLI table runner"
```

---

## Phase 2 — Deep-Research Workstreams (fan-out, then verify)

> **Execution note (ultracode):** Phases 2–3 are the natural place for a Workflow. Fan out one researcher per workstream (Tasks 8–11 are independent), each producing a cited `research/NN-*.md`; then run an adversarial verification pass (Task 13) that checks every load-bearing claim and number against primary sources before synthesis. Use the `deep-research` skill's methodology (fan-out search → fetch → verify → cite). Each note MUST cite primary sources (papers, official docs, vendor spec sheets) — not blog summaries where a primary exists.

### Task 8: Frontier map — the three families

**Files:**
- Create: `research/01-families.md`

- [ ] **Step 1: Research & write.** Produce a structured note answering, for EACH of the three families, with citations:
  - **KV-tiering/offloading:** vLLM PagedAttention, FlexGen, DeepSpeed ZeRO-Inference, LMCache, Mooncake. For each: mechanism, what it solves, what it does NOT solve, latency vs throughput regime, CPU vs GPU dependence, license.
  - **Sparse/eviction attention:** StreamingLLM (attention sinks), H2O, SnapKV, Scissorhands, Quest, InfLLM. For each: eviction/selection heuristic, measured quality retention, typical sparsity achieved, whether it helps interactive latency.
  - **Memoryless/streaming-state:** Mamba/S4, RWKV, linear attention; MemGPT/Letta for cross-session memory. For each: state size vs N, CPU-friendliness, known quality gaps vs full attention at long range.
- [ ] **Step 2: Fill the comparison table** with columns: family · exemplar · solves-capacity? · solves-rot? · CPU-first fit · maturity/license · white-space. This table feeds `FEASIBILITY.md` §3.
- [ ] **Step 3: Acceptance check.** Every exemplar has ≥1 primary citation; every quantitative claim (sparsity %, quality delta) has a source line. No uncited numbers.
- [ ] **Step 4: Commit** `git add research/01-families.md && git commit -m "research: frontier map of three algorithmic families"`

### Task 9: Soviet theoretical lineage → modern mechanisms

**Files:**
- Create: `research/02-soviet-lineage.md`

- [ ] **Step 1: Research & write** each lineage row from the spec table with a citation to the original work (or authoritative history) AND its concrete modern mechanism mapping: Stratonovich (nonlinear filtering → sufficient-statistic state / SSM & Kalman-Bucy lineage); Markov (normal algorithms; Markov property → state-over-history); Kolmogorov (complexity / MDL → context compression budget); Kotelnikov (sampling theorem → how-little-to-retain); Lyapunov/Glushkov (logical schemes / algebra of algorithms → formal control chains); Pospelov (situational control / semantic nets → cross-session semantic memory); Pontryagin/Kantorovich (optimal control / optimal allocation → hot-set policy).
- [ ] **Step 2: Write the synthesis thesis** (validated, not asserted): does the memoryless-streaming path have theoretical backing as an answer to BOTH memory and hallucination? State honestly where the analogy is rigorous vs. rhetorical.
- [ ] **Step 3: Acceptance check.** Each historical claim cited; each modern mapping links to a real technique from Task 8. Flag any lineage where the mapping is weak.
- [ ] **Step 4: Commit** `git add research/02-soviet-lineage.md && git commit -m "research: Soviet theoretical lineage mapped to modern mechanisms"`

### Task 10: Context-rot quality axis

**Files:**
- Create: `research/03-context-rot.md`

- [ ] **Step 1: Research & write** the evidence base for context degradation: lost-in-the-middle, RULER, needle-in-a-haystack, "context rot" studies. Quantify: at what N does measured accuracy fall for current long-context models, and by how much.
- [ ] **Step 2: Argue the shared-solution claim** with evidence: does relevance-based selection/compression measurably RECOVER quality (cite sparse-attention/eviction papers reporting quality retention or improvement)? This is the linchpin of the "less-but-smarter = memory AND quality" thesis.
- [ ] **Step 3: List the metrics** we'd use to measure quality in the method-C spike (RULER, NIAH variants, task-level eval).
- [ ] **Step 4: Acceptance check.** Every accuracy/degradation number cited. Distinguish claims that are established from claims that are contested.
- [ ] **Step 5: Commit** `git add research/03-context-rot.md && git commit -m "research: context-rot quality axis + shared-solution evidence"`

### Task 11: Competitive & market analysis + fintech + JVM/Panama

**Files:**
- Create: `research/04-competitive-market.md`, `research/05-jvm-panama.md`

- [ ] **Step 1: Competitive landscape** (`04`): position vs Redis, Apache Ignite, Alluxio, Chronicle, RocksDB, Hazelcast (what memory-tiering each does, why none is an LLM-context memory manager) and vs the LLM-native incumbents (LMCache, Mooncake, MemGPT). Identify the concrete white-space consistent with the model's numbers.
- [ ] **Step 2: Fintech pains** (`04`): antifraud, contract analysis, RAG over regulatory docs, transaction processing, agentic systems — for each, is it batch or interactive, and does the CPU-first long-context value prop actually help? Cite market/industry sources.
- [ ] **Step 3: Democratization wedge** (`04`): evidence for local/edge LLM trend (llama.cpp, Ollama, GGUF) as the beachhead for "solo devs vs giants".
- [ ] **Step 4: JVM/Panama assessment** (`05`): honest analysis of native-core + JVM-framework split via Panama FFI (Foreign Function & Memory API) — zero-copy `MemorySegment`, off-heap, NUMA, GC-outside-hot-path. Cite JEP/official docs. Verdict: is the split sound, and what are the failure modes?
- [ ] **Step 5: Acceptance check.** Each competitor claim and market claim cited; JVM verdict grounded in official Panama docs.
- [ ] **Step 6: Commit** `git add research/04-competitive-market.md research/05-jvm-panama.md && git commit -m "research: competitive/market analysis + JVM/Panama assessment"`

---

## Phase 3 — Verification & Synthesis

### Task 12: Build SOURCES.md + footnote the model's constants

**Files:**
- Create: `SOURCES.md`
- Modify: `calc/hardware_profiles.py`, `calc/model_profiles.py` (add source comments)

- [ ] **Step 1: Collect** every citation from `research/*.md` into `SOURCES.md`, deduplicated, each with a one-line annotation (what it supports).
- [ ] **Step 2: Footnote model constants.** For every bandwidth/capacity in `hardware_profiles.py` and every architecture number in `model_profiles.py`, add a comment `# src: <SOURCES.md key>` pointing to a vendor spec sheet or paper. Any number without a source must be relabeled as an explicit assumption.
- [ ] **Step 3: Commit** `git add SOURCES.md calc/hardware_profiles.py calc/model_profiles.py && git commit -m "docs: SOURCES.md + source-footnote model constants"`

### Task 13: Adversarial verification pass

**Files:**
- Create: `research/VERIFICATION.md`

- [ ] **Step 1: For each load-bearing claim** across all `research/*.md` and each headline number from the model, attempt to REFUTE it against a primary source. Record: claim · source checked · verdict (CONFIRMED / REVISED / REFUTED) · corrected value if any.
- [ ] **Step 2: Apply corrections** back into the relevant `research/*.md` and, if a model constant was wrong, into the calc profiles (re-run `python -m pytest` and `python -m calc.cli` after any calc change).
- [ ] **Step 3: Acceptance check.** No REFUTED claim remains in any note without being removed or corrected. `python -m pytest -q` still passes.
- [ ] **Step 4: Commit** `git add -A && git commit -m "research: adversarial verification pass + corrections"`

### Task 14: Synthesize FEASIBILITY.md

**Files:**
- Create: `FEASIBILITY.md`

- [ ] **Step 1: Write the report** following the spec §7 structure, integrating the verified research and the model's actual numbers/figures:
  1. Problem from first principles (2 objects, 2 pains, CPU-first).
  2. Quantitative model + figures (embed `figures/*.png`; state the tok/s границы per regime, CPU vs GPU, per family).
  3. Three families — comparison (from Task 8 table).
  4. Soviet theoretical lineage (from Task 9).
  5. Context-rot quality axis (from Task 10).
  6. JVM verdict (from Task 11 `05`).
  7. Competitive landscape + fintech + democratization wedge (from Task 11 `04`).
  8. **Go/No-Go per regime** (batch / interactive) — grounded in model numbers.
  9. Recommended next spike (method C): the single riskiest assumption to test with real code, and how.
- [ ] **Step 2: Embed a decision matrix** (family × [capacity, rot, CPU-first, maturity, white-space]) with the recommended direction and explicit reasoning.
- [ ] **Step 3: Commit** `git add FEASIBILITY.md figures/*.png && git commit -m "docs: FEASIBILITY.md — decision-grade feasibility report"`

### Task 15: Final self-review against Definition of Done

**Files:**
- Modify: `FEASIBILITY.md` (fixes only)

- [ ] **Step 1: Check every DoD box** from the spec §8:
  - Numbers not slogans (per-regime tok/s stated)? 
  - CPU-limit ("uйти в CPU без потери мощностей") frontier shown — for which models/families it's real?
  - Riskiest assumption named + method-C test defined?
  - Verdict states family × niche × why-it-can-compete?
  - Every external claim cited; PagedAttention/MemGPT precedents named honestly?
- [ ] **Step 2: Fix any gap inline**, re-run `python -m pytest -q` if calc touched.
- [ ] **Step 3: Commit** `git add -A && git commit -m "docs: final DoD self-review pass on feasibility study"`

---

## Self-Review (author check against spec)

- **Spec coverage:** Q1→Tasks 1–7 (model) + Task 14 §2. Q2→Tasks 10,14 §5. Q3→Tasks 5,6,8,9,14 §3–4,8. Q4→Task 11,14 §6–7. Three families→Tasks 8,14 §3. Soviet lineage→Task 9. CPU-first→Tasks 4,5,6 (cpu_only profile, MoE/SSM), 14 §2,8. JVM-as-framework→Task 11 `05`, 14 §6. Deep research (40+)→Phase 2 + Task 13. Deliverables (FEASIBILITY.md/calc/SOURCES.md)→Tasks 14,7,12. DoD→Task 15. **No spec section unmapped.**
- **Placeholder scan:** calc steps contain full runnable code + expected outputs; research steps contain explicit question-sets, output format, and citation acceptance criteria (the research analog of complete content). No TBD/TODO.
- **Type consistency:** `ModelProfile`, `Tier`, `StepBytes`, `HardwareProfile`, `ScenarioResult` names and fields (`weight_bytes`, `kv_bytes`, `active_weight_bytes`, `kv_state_bytes`, `bandwidth`, `capacity`, `tokens_per_second`, `kv_tier_name`) are used consistently across Tasks 1–7 and the tests. `evaluate()`/`bytes_per_step()`/`place_in_tiers()`/`kv_cache_bytes()` signatures match their call sites.
