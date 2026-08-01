# Product boundary: shipping the app, keeping the engine

**Requirement (2026-07-31):** the legal appliance is a product *on* our engine. A customer must be
able to take the application into their own contour, while the engine stays ours.

That is a delivery requirement, not a layering preference, and it changes what "separate" means: the
engine must **run on their box without becoming theirs**.

---

## What the measurement said

Before designing anything, the actual coupling was measured rather than assumed.

**The import graph was already correct.** `ramcrusher/` and `calc/` import only each other;
`service/` imports no tenant; `integrations/*` import the engine, never the reverse. Nothing had to
be untangled at the dependency level.

**The content leaked, though — and it reached a customer.** Three places in the engine hardcoded one
tenant:

| leak | consequence |
|---|---|
| `service/llm.py` — `"Контекст из базы клуба:"` in `_messages` | **every** prompt, in **every** product. A lawyer asking about a penalty clause was told the evidence came from a social club's database |
| `service/__init__.py` — `"""Atlanty RAG sidecar package."""` | the shared engine described itself as one customer's |
| `service/etl.py` — club `_KIND_LEAD` vocabulary | a **dead duplicate** of `integrations/atlanty/etl.py` (identical function set, zero code importers) left behind by the PR #2 decoupling |

The legal app never imported Atlanty. The club reached it **through the engine**.

**The delivery surface is tiny.** Everything the legal app takes from the engine:

```
RagConfig · make_stream_fn · build_index · retrieve_and_pack
```

Four symbols and a config class — once the legal-only modules move into the app (below). That is
small enough to freeze, document and compile.

**The research core does not ship at all.** `integrations/legal/` references neither `ramcrusher/`
nor `calc/`. KV offload, tiering, the sparse-attention work, the calc model — none of it is needed
to run the appliance, so none of it enters the customer's box. The part the project treats as its
crown jewels is already on the right side of the line.

---

## Done in this change

- **`service/etl.py` deleted.** Dead club code inside the engine; the tenant's own copy is the live
  one (15 importers).
- **Context label is neutral and configurable.** `DEFAULT_CONTEXT_LEAD = "Контекст:"`, overridable
  per tenant (`RAG_CONTEXT_LEAD`, or a tenant config). Atlanty's club wording moved to
  `integrations/atlanty/config.py:CONTEXT_LEAD`, where customer vocabulary belongs.
- **`service/__init__.py`** now describes the engine, with the rule stated in it: *a string naming
  one customer inside this package is a bug — it ships to all of them.*
- **`tests/test_layering.py`** makes the boundary a build failure: the engine may not import a
  tenant, the research core may not import the engine or tenants, tenants may not import each other,
  the engine may not carry customer vocabulary **in string literals**, and the legal app's engine API
  may not grow beyond the documented set without a deliberate edit. Verified by mutation — putting
  the club string back makes it fail.

  Scoped to string literals on purpose: comments and docstrings naming a tenant ("see
  `integrations/atlanty/` for a worked example") are legitimate and invisible to the running system.
  The first version flagged prose too and failed on its own explanatory comments — over-broad rules
  get deleted, not obeyed.

---

## Still to do, in order

1. **Move the legal-only modules into the app.** 452 lines currently sit in the engine but are used
   by legal alone: `documents` (8 references), `extract` (4), `review` (4), `draft` (3),
   `summarize` (3), `structure` (1). Against 1070 lines of genuinely shared engine, that is a third
   of `service/` that is really the legal product. Their tests move with them.
2. **Make the engine an installable package** — no `pyproject.toml` exists anywhere yet, so nothing
   is a distributable unit today.
3. **State the terms.** There is **no LICENSE file in the repository at all**, so what a customer may
   do with a delivered artifact is currently undefined. This is the most urgent gap for a product
   about to be handed over, and it is a commercial decision, not an engineering one.
4. **Decide the artifact form** (see below).
5. **Detach the harness from a tenant.** `bench/` imports `integrations.atlanty.etl` and
   `spike.atlanty_retrieval_eval` for its golden set — the engine's quality gate depends on one
   customer's data. The fixture should move into `bench/`.

---

## How the engine stays ours — honestly ordered

The customer runs the software on their own hardware, offline, by design: that is the entire
sovereignty pitch. So they physically possess whatever is delivered, and the protections are about
**raising cost and defining rights**, not about making appropriation impossible.

1. **Licence.** The only measure that is actually enforceable, and the only one currently missing
   entirely. Engine proprietary; application under whatever the contract says.
2. **A narrow frozen API.** Four functions. It is what makes an opaque artifact practical at all,
   and it lets the engine's internals change without touching the customer's app.
3. **A compiled wheel** (Nuitka/Cython → `.pyd`/`.so`). Turns "copy the `.py`" into "reverse-engineer
   machine code". A real barrier; not an absolute one. Shipping `.pyc` would be theatre — bytecode
   decompiles trivially.
4. **A build stamp** — customer id and version baked into the artifact, so a leaked copy is
   traceable.
5. **A container image** as the delivery unit for the on-prem contour, with the compiled engine
   inside. Note that `docker export` recovers whatever is in the image, which is exactly why step 3
   has to come first.

**What is worth saying plainly:** the engine is ~1070 lines of well-tuned glue over BM25, fastembed
and llama.cpp. A competent team can rewrite it. What they cannot cheaply reproduce is the
*measurements* behind the tuning — the bench harness, the RU eval sets, and the constants each
experiment established (the 3.22 tokens-per-word budget correction, structure-aware chunking at
0.406 → 0.812 grounding, the KV `dtype_bytes` fix, the AVX-512 and MoE numbers). Those live in
`bench/`, `spike/` and `docs/optimization/`, none of which ships. The moat is already outside the
box; keeping the engine binary protects the convenience, and the measurements protect the advantage.
