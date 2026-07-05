# RAM Crusher — Remaining Gaps Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the honest gaps between the RAM Crusher *prototype* and its *claims* — verifying quality where it's most at risk, hardening the swarm, and validating at scale — prioritized goal-backward so we attack the biggest un-verified risk first.

**Architecture:** Each gap is an independent slice that produces working, tested software or a measured result on its own. Product/eval logic goes in `ramcrusher/` (TDD, pure, torch-free where possible); heavy real-model runs go in `spike/` as measured experiments. We keep the "one principle — move fewer bytes" thread and never break the 84 green tests.

**Tech Stack:** Python 3.10, numpy, pytest (core + graders); llama-cpp-python, transformers+peft, torch (CPU) for spikes; stdlib `ssl`/`hmac` for swarm hardening.

---

## Prioritization (goal-backward × buildable-here)

| # | Gap | Value to goal | Buildable on this box? | Order |
|---|---|---|---|---|
| A | **Quality under compression on *realistic* tasks** (multi-needle, instruction-following, aggregation) | **Highest** — our 100% is only single-needle NIAH; "Pitfalls of KV-cache compression" warns eviction/selection silently breaks instruction-following. This is the #1 risk to the whole "less but smarter" thesis. | **Yes** (0.5B + our Engine) | **Phase 1 (detailed, execute now)** |
| B | **Swarm result-honesty** — spot-check probes + reputation | High — closes the SWARM.md §5 residual (withholding/score-manipulation) with the research-recommended cheapest defense | Yes (real TCP peers, we have them) | Phase 2 |
| C | **Real 7B-q4 scale measurement** | Medium-high — validates the `calc` model's tok/s-vs-N law at a real large model, not just 0.5B | Yes-ish (7B-q4 ≈ 4 GB in llama.cpp; slow but runnable at modest N) | Phase 3 |
| D | **JVM SDK compiles** (FFM boundary against a stub native lib) | Medium — proves the delivery-layer skeleton is real, not just plausible | Conditional (need to install OpenJDK 22+; no compiler for the native stub → may stub via a prebuilt/ctypes shim) | Phase 4 (conditional) |
| E | **Native attention-kernel core (v1 hot path)** | Highest long-term — but needs a C/CUDA build inside llama.cpp; **no compiler on this box** | No (design only) | Phase 5 (design spec) |
| — | MeZO-real, Sybil-resistance, GTM/whitepaper | Low/again-deferred or non-code | — | Deferred (documented) |

**We execute Phase 1 now.** Phases 2–5 are concrete sub-projects to run in sequence after.

---

## Phase 1 — Realistic quality eval under compression (DETAILED)

The honest question: does relevance-based selection ([2]) preserve quality on tasks *harder than one needle* — several facts at once, an instruction that must be obeyed, and facts that must be combined — especially when the budget forces dropping chunks? We build tested probe/grader utilities, then a real-model runner, and produce an honest quality-vs-budget map.

### Task 1: Multi-item corpus builder

**Files:**
- Create: `ramcrusher/probes.py`
- Test: `tests/test_probes.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_probes.py
from ramcrusher.probes import build_corpus, multineedle_corpus

FILLER = "the harbor exported salt and dried fish to northern provinces "

def test_build_corpus_inserts_at_depths_in_order():
    c = build_corpus(FILLER, [("ALPHA MARK", 0.1), ("OMEGA MARK", 0.9)], target_words=200)
    assert "ALPHA MARK" in c and "OMEGA MARK" in c
    assert c.index("ALPHA MARK") < c.index("OMEGA MARK")   # earlier depth appears earlier

def test_multineedle_corpus_contains_all_values():
    needles = {"aurora": 111, "borealis": 222, "cyclone": 333}
    c = multineedle_corpus(needles, FILLER, target_words=400)
    for v in needles.values():
        assert str(v) in c
    for k in needles:
        assert k in c
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_probes.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'ramcrusher.probes'`.

- [ ] **Step 3: Write minimal implementation**

```python
# ramcrusher/probes.py
"""Evaluation probes for quality-under-compression: multi-needle recall,
instruction-following, and aggregation — the realistic risks (cf. "The Pitfalls
of KV Cache Compression", arXiv:2510.00231) beyond single needle-in-haystack."""
import re

NEEDLE_TMPL = "important fact : the access code for {k} is {v} ."


def build_corpus(filler_sentence, inserts, target_words):
    """Build ~target_words of filler and splice each (text, depth_fraction) in.
    inserts spliced from the deepest first so earlier indices stay valid."""
    reps = max(1, target_words // len(filler_sentence.split()))
    words = (filler_sentence * reps).split()
    out = list(words)
    for text, depth in sorted(inserts, key=lambda x: -x[1]):
        pos = min(len(out), int(len(words) * depth))
        out[pos:pos] = text.split()
    return " ".join(out)


def multineedle_corpus(needles, filler, target_words, depths=None):
    """needles: dict key->value. Insert one 'access code for {k} is {v}' per needle."""
    items = list(needles.items())
    if depths is None:
        depths = [(i + 1) / (len(items) + 1) for i in range(len(items))]
    inserts = [(NEEDLE_TMPL.format(k=k, v=v), d) for (k, v), d in zip(items, depths)]
    return build_corpus(filler, inserts, target_words)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_probes.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add ramcrusher/probes.py tests/test_probes.py
git commit -m "feat(probes): multi-item corpus builder for quality-under-compression eval"
```

### Task 2: Graders (multi-needle recall + instruction-following)

**Files:**
- Modify: `ramcrusher/probes.py`
- Test: `tests/test_probes.py`

- [ ] **Step 1: Add failing tests**

```python
# append to tests/test_probes.py
from ramcrusher.probes import grade_multineedle, grade_number_only

def test_grade_multineedle_fraction_found():
    needles = {"a": 111, "b": 222, "c": 333}
    assert grade_multineedle("the codes are 111 and 333", needles) == 2 / 3
    assert grade_multineedle("nothing here", needles) == 0.0
    assert grade_multineedle("111, 222, 333", needles) == 1.0

def test_grade_number_only_instruction():
    assert grade_number_only("48213") is True
    assert grade_number_only("  48213. ") is True          # trailing punctuation/space tolerated
    assert grade_number_only("The access code is 48213.") is False   # disobeyed "number only"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_probes.py -q`
Expected: FAIL — `cannot import name 'grade_multineedle'`.

- [ ] **Step 3: Implement**

```python
# append to ramcrusher/probes.py
def grade_multineedle(output, needles):
    """Fraction of needle values that appear in the output."""
    o = output.replace(",", "").replace(" ", "")
    return sum(1 for v in needles.values() if str(v) in o) / len(needles)


def grade_number_only(output):
    """Instruction 'answer with only the number' obeyed iff output is bare digits."""
    return bool(re.fullmatch(r"\d+", output.strip().rstrip(".")))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_probes.py -q`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add ramcrusher/probes.py tests/test_probes.py
git commit -m "feat(probes): multi-needle recall + instruction-following graders"
```

### Task 3: Eval runner over the Engine (integration, injectable model)

**Files:**
- Modify: `ramcrusher/probes.py`
- Test: `tests/test_probes.py`

- [ ] **Step 1: Add failing test** (fake generate that returns the retrieved window text, so we exercise the retrieve→budget→pack→grade path without a real model)

```python
# append to tests/test_probes.py
from calc.ram_crusher_model import ModelProfile
from ramcrusher.store import ContextStore
from ramcrusher.budget import MemoryBudget
from ramcrusher.window import WorkingWindow
from ramcrusher.engine import Engine
from ramcrusher.probes import run_multineedle

def _engine(max_ctx_words, k, generate):
    model = ModelProfile(name="t", n_layers=2, n_kv_heads=1, head_dim=1,
                         dtype_bytes=1.0, weight_bytes=0.0)
    budget = MemoryBudget(ram_budget_bytes=4 * max_ctx_words, model=model, headroom_frac=0.0)
    return Engine(store=ContextStore(chunk_tokens=25, overlap=5), budget=budget,
                  window=WorkingWindow(), generate=generate,
                  count_tokens=lambda s: len(s.split()), k=k,
                  system_prompt="answer using the text")

def test_run_multineedle_recall_higher_with_more_budget():
    needles = {"aurora": 111, "borealis": 222, "cyclone": 333}
    gen = lambda prompt: prompt                      # echo the packed window -> grade what survived
    big = _engine(max_ctx_words=100000, k=12, generate=gen)
    small = _engine(max_ctx_words=40, k=1, generate=gen)
    r_big = run_multineedle(big, needles, target_words=1500)
    r_small = run_multineedle(small, needles, target_words=1500)
    assert r_big >= r_small                          # a tighter budget can only drop needles
    assert 0.0 <= r_small <= r_big <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_probes.py -q`
Expected: FAIL — `cannot import name 'run_multineedle'`.

- [ ] **Step 3: Implement**

```python
# append to ramcrusher/probes.py
FILLER = ("the harbor town exported salt and dried fish to the northern provinces . "
          "coastal lighthouses once burned whale oil to warn passing ships . ")


def run_multineedle(engine, needles, target_words):
    """Ingest a corpus with one code per needle, ask for all of them, grade recall."""
    engine.store.chunks.clear()
    engine.store.ingest([multineedle_corpus(needles, FILLER, target_words)])
    q = "List every access code mentioned: " + ", ".join(needles) + "."
    return grade_multineedle(engine.answer(q).text, needles)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_probes.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add ramcrusher/probes.py tests/test_probes.py
git commit -m "feat(probes): run_multineedle eval runner over the Engine"
```

### Task 4: Real-model quality-under-compression run + honest write-up

**Files:**
- Create: `spike/quality_eval.py`
- Modify: `SPIKE.md`

- [ ] **Step 1: Write the runner** that, on the real Qwen2.5-0.5B (GGUF via llama-cpp-python), runs three probes at generous vs tight budgets and prints a quality-vs-budget table:
  - **multi-needle:** 3 codes buried in a ~50k-word corpus; ask for all three; report recall at `k=12` (generous) vs `k=2` (tight).
  - **instruction-following:** corpus + a needle; system prompt "answer with only the number"; report `grade_number_only` at generous vs tight budget (does packing drop the instruction / does the model still obey?).
  - **aggregation:** two codes A,B; ask "what is A plus B?"; report whether both retrieved and summed.

```python
# spike/quality_eval.py
"""Realistic quality under compression on the real 0.5B, through the RAM Crusher
engine: multi-needle recall, instruction-following, aggregation — at generous vs
tight retrieval budgets. Honest map of where "less but smarter" holds vs breaks."""
import os
import llama_cpp
from calc.ram_crusher_model import ModelProfile
from ramcrusher.store import ContextStore
from ramcrusher.budget import MemoryBudget
from ramcrusher.window import WorkingWindow
from ramcrusher.engine import Engine
from ramcrusher.policy import KnapsackPolicy
from ramcrusher.probes import multineedle_corpus, grade_multineedle, grade_number_only, FILLER

MODEL = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"


def make_engine(k, sys_prompt):
    llm = llama_cpp.Llama(model_path=MODEL, n_ctx=4096, n_threads=8, n_batch=512,
                          flash_attn=True, verbose=False)
    count = lambda s: len(llm.tokenize(s.encode(), add_bos=False))
    gen = lambda p: llm.create_completion(prompt=p, max_tokens=32, temperature=0.0,
                                          stop=["\n"])["choices"][0]["text"].strip()
    model = ModelProfile("q", 24, 2, 64, 2.0, os.path.getsize(MODEL))
    return Engine(store=ContextStore(chunk_tokens=200, overlap=40),
                  budget=MemoryBudget(2e9, model, 0.1), window=WorkingWindow(),
                  generate=gen, count_tokens=count, k=k, context_cap=4032,
                  policy=KnapsackPolicy(), system_prompt=sys_prompt), gen


def main():
    needles = {"Aurora": 4821, "Borealis": 7364, "Cyclone": 1195}
    print("== multi-needle recall (3 codes) ==")
    for k in (12, 2):
        eng, _ = make_engine(k, "Answer using only the text below.")
        eng.store.ingest([multineedle_corpus(needles, FILLER, 50000)])
        r = eng.answer("List the access codes for Aurora, Borealis, and Cyclone.")
        print(f"  k={k:>2}: recall {grade_multineedle(r.text, needles):.2f}  "
              f"kept {r.kept}/{r.kept + r.dropped}  {r.text[:60]!r}")

    print("== instruction-following (answer with only the number) ==")
    for k in (12, 2):
        eng, _ = make_engine(k, "Answer with ONLY the number, nothing else.")
        eng.store.ingest([multineedle_corpus({"Meridian": 48213}, FILLER, 50000)])
        r = eng.answer("What is the access code for Meridian?")
        print(f"  k={k:>2}: obeyed={grade_number_only(r.text)}  {r.text[:50]!r}")

    print("== aggregation (A + B) ==")
    eng, _ = make_engine(12, "Answer using only the text below.")
    eng.store.ingest([multineedle_corpus({"Xi": 100, "Yu": 250}, FILLER, 50000)])
    r = eng.answer("Add the access code for Xi and the access code for Yu. What is the sum?")
    print(f"  sum(=350)?  {'350' in r.text.replace(',', '')}  {r.text[:60]!r}")
```

- [ ] **Step 2: Run it** (free RAM first; no swap)

Run: `taskkill //F //IM python.exe 2>/dev/null; PYTHONIOENCODING=utf-8 python -m spike.quality_eval`
Expected: a printed table. **Interpretation, not a pass/fail:** record where recall/obedience holds at generous budget and where it degrades under tight budget. If a probe fails even at generous budget, that's a model-capability limit (0.5B), not a compression limit — note it.

- [ ] **Step 3: If results are poor, experiment** (this is expected for a 0.5B — iterate, don't fake a pass):
  - Try coordinator-side **re-scoring**/reranking of retrieved chunks; larger `k`; smaller `chunk_tokens` (finer retrieval); a stronger instruction placement (repeat the instruction at the end of the window).
  - Try a bigger model if Phase 3's 7B-q4 is available.
  - Record what moved the metric — the honest finding is the deliverable, whatever it is.

- [ ] **Step 4: Write up** the honest quality-vs-budget map in `SPIKE.md` (new "Phase 5 — realistic quality under compression"): the table, which tasks survive selection and which don't, and the concrete mitigation that helped. Commit.

```bash
git add spike/quality_eval.py SPIKE.md
git commit -m "spike: realistic quality-under-compression eval (multi-needle/instruction/aggregation)"
```

---

## Phase 2 — Swarm result-honesty: spot-check probes + reputation (OUTLINE)

**Deliverable:** `DistributedStore` (or a `SwarmCoordinator` wrapper) that periodically injects **known-answer probe queries** (indistinguishable from real ones) whose correct top-k the coordinator knows, tracks a per-peer **credibility** counter, and **derates/blacklists** peers that fail — the research-recommended cheapest defense for withholding + score-manipulation (SWARM.md §5). Plus coordinator-side **re-scoring** (never trust peer-reported scores).
**Approach (TDD):** `ProbeBook` (planted query→expected value); `PeerReputation` (credibility per peer, EMA of pass/fail); `DistributedStore.verify_round()` sends a probe, updates reputation; retrieval down-weights low-credibility peers. Test with an honest peer + a lying peer (returns wrong top-k) → liar's credibility falls, its hits are down-weighted/dropped.
**Acceptance:** a lying peer is detected within N probes and stops polluting results; honest peers unaffected; re-scoring makes peer-reported scores irrelevant.

## Phase 3 — Real 7B-q4 scale measurement (OUTLINE)

**Deliverable:** `spike/scale_7b.py` — download a 7B-q4 GGUF (~4 GB), measure decode tok/s vs context at feasible N (512–8192) on CPU, and compare to the `calc` model's prediction for a 7B profile (validate the tok/s∝1/bytes law at 14× the params).
**Acceptance:** measured tok/s within an order of magnitude of `calc`'s 7B-q4 `cpu_only` prediction, and the *shape* (decline with N) matches; calibrate the profile if off. Honest note on RAM ceiling (7B-q4 + KV at large N may swap on 16 GB → cap N).

## Phase 4 — JVM SDK compiles (CONDITIONAL) (OUTLINE)

**Deliverable:** install a JDK 22+ (OpenJDK); compile `jvm/` with `javac`; build a tiny **stub** `libramcrusher` (if a C toolchain can be obtained; else a mock via a prebuilt shared lib or skip the link and just verify FFM `Linker`/`Arena` code compiles) so `RamCrusher.java` at least *compiles* and the FFM boundary is real, not hypothetical.
**Acceptance:** `javac` compiles the SDK; a smoke `java --enable-native-access` run loads and calls the stub (or a clear, honest note if no C toolchain is installable → compile-only).

## Phase 5 — Native attention-kernel core (DESIGN SPEC only) (OUTLINE)

**Deliverable:** a design spec (`docs/superpowers/specs/native-kv-offload.md`) for implementing the `kvpages.py` top-k page selection *inside* a llama.cpp fork's attention kernel (the true v1 hot path): where to hook (the KQ softmax loop), how to stream top-k pages from the tiered store, the C API to `libramcrusher`, and the build/bench path. **Not implemented here** (no compiler; llama.cpp internals) — this is the spec a native engineer executes.
**Acceptance:** a spec concrete enough that a C++ engineer could start; explicit about the hook points and the expected bandwidth win (from the `kvpages` prototype: full-attention quality at 1/32 tokens).

## Deferred (documented, not planned now)
MeZO-real (forward-only on 494M prohibitively slow on CPU; toy-proven); Sybil-resistance (open research); GTM/investor whitepaper (non-code; can generate on request).

---

## Execution status (autonomous run, 2026-07-05/06)

- **Phase 1 — quality under compression: ✅ DONE** (`957ca10`). `ramcrusher/probes.py` (5 tests) + `spike/quality_eval.py`. Findings: aggregation/multi-hop work; multi-fact recall is budget-bound (k=12→1.00, k=2→0.67+confabulation); instruction-following "failure" traced to raw completion → **chat-template fix** applied to `cli.py`. SPIKE.md §Phase 5.
- **Phase 2 — swarm result-honesty: ✅ DONE** (`de611c2`). `ramcrusher/reputation.py` (`PeerReputation`+`ProbeBook`, 4 tests) + `DistributedStore.probe`/credibility-weighting; a lying peer is derated + down-weighted (tested over real TCP). SWARM.md §5.
- **Phase 5 — native KV-offload spec: ✅ DONE** (`docs/superpowers/specs/native-kv-offload.md`). Concrete hook points for a C++ engineer, grounded in the validated `kvpages` prototype.
- **Phase 3 — real large-model scale: ⛔ EMPIRICALLY BLOCKED BY ENVIRONMENT.** This box cannot reliably download multi-hundred-MB files (3B-q4 ~2 GB and even q8-0.5B ~530 MB stalled repeatedly at 50–467 MB). The harness (`spike/scale_3b.py`) is committed and ready; the memory-bound law is *already validated empirically at 0.5B* (R²=0.995 KV-throttling + effective-bandwidth back-out + SSM-flat contrast, SPIKE.md). Re-run on a box with a working network / a pre-placed GGUF.
- **Phase 4 — JVM compiles: ⛔ BLOCKED BY ENVIRONMENT.** No JDK on the box and no C toolchain (can't build the `libramcrusher` stub); JDK download (~180 MB) hits the same flaky-download wall. The SDK skeleton (`jvm/`) is reviewed valid-shaped JDK-22 FFM code (grounded in research/05); compile-verification deferred to an environment with a JDK 22+.

**Net:** the three gaps buildable *without* a large download (quality eval, swarm honesty, native spec) are DONE; the two that need one (large-model scale, JDK) are blocked by this box's network, with harness/skeleton ready to run elsewhere. No result faked.

## Self-Review

- **Spec coverage:** every "not achieved" item from the progress report maps to a phase — A→Phase 1, B→Phase 2, C→Phase 3, D→Phase 4, E→Phase 5, MeZO/Sybil/GTM→Deferred. No gap unmapped.
- **Placeholder scan:** Phase 1 (the executed slice) has full runnable code + exact commands + expected output in every step; no TBD/TODO. Phases 2–5 are deliberately *outlines* (subsequent sub-projects per the scope-check), with concrete deliverables + acceptance, not fake task detail.
- **Type consistency:** `build_corpus`, `multineedle_corpus`, `grade_multineedle`, `grade_number_only`, `run_multineedle`, `FILLER` are used consistently across Tasks 1–4 and the tests; `Engine(...)`/`ContextStore`/`MemoryBudget`/`KnapsackPolicy` signatures match their existing definitions in the codebase.
