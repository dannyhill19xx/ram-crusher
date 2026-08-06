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

> **Corrected 2026-08-06.** Both claims below turned out to be wrong, and the second was wrong on
> the day it was written.
>
> **The surface is fifteen symbols, not four.** The legal-only modules never moved into the app;
> the plan changed and they stayed in `service/`, which the app now reaches through the wheel. The
> real contract is `RagConfig`, `make_stream_fn`, `make_token_counter`, `build_index`,
> `retrieve_and_pack`, `search_clauses`, `clause_bodies`, `clause_numbers_in`, `extract`,
> `extract_fields`, `ingest_document`, `pages_to_docs`, `draft_from_template`, `review_document`,
> `map_reduce_summarize` — 15 names across 9 modules, listed and asserted in
> `tests/test_layering.py`. Still small enough to freeze and compile; four was never the number.
>
> **The research core does ship — five modules of it.** `integrations/legal/` did reference neither
> `ramcrusher/` nor `calc/`, and that is exactly why the claim was misleading: the app reaches them
> **through the engine**, the same way the club vocabulary reached the lawyer. `service/config.py`
> pulls `calc.ram_crusher_model` and `ramcrusher.budget`; `service/rag.py` pulls `ramcrusher.store`,
> `retriever` and `policy`. Running the appliance requires all five.
>
> What survives is the part that matters, and it is now asserted rather than asserted-about: KV
> offload, tiering, sparse attention, the swarm and reputation work stay home. 5 of 23 infrastructure
> modules travel, and they are plumbing — a store, a retriever, a knapsack policy, a memory budget,
> a model profile. `scripts/build_engine_package.py` names them explicitly and
> `tests/test_engine_package.py` fails if the list and the code disagree in either direction.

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

  *Since the split, the API half runs in the opposite direction: the app's source is no longer here
  to walk, so the test imports each of the 15 names and fails when the engine stops providing one.
  Deciding what ships moved to `tests/test_engine_package.py`, which checks the staged artifact
  rather than inferring it from the app's imports.*

  Scoped to string literals on purpose: comments and docstrings naming a tenant ("see
  `integrations/atlanty/` for a worked example") are legitimate and invisible to the running system.
  The first version flagged prose too and failed on its own explanatory comments — over-broad rules
  get deleted, not obeyed.

---

## Still to do, in order

*Status as of 2026-08-06, when the application moved to its own repository.*

1. ~~**Move the legal-only modules into the app.**~~ **Not done, and deliberately abandoned.** The
   452 lines are still in `service/`. Moving them would have split document parsing, extraction and
   summarisation away from the structure-aware chunker they share, and the app would have imported
   half of a split anyway. They are part of the engine's API instead — which is most of why the
   frozen surface is 15 symbols rather than four. Recorded as a changed decision, not an omission.
2. ✅ **Make the engine an installable package.** `scripts/build_engine_package.py` builds the
   `ramcrusher-engine` wheel from an explicit allow-list. `dist/` is gitignored; the wheel is
   rebuilt, never committed.
3. **State the terms.** There is **still no LICENSE file in the repository**, so what a customer may
   do with a delivered artifact remains undefined. Now the most urgent gap by a wide margin: the
   application is in a separate repository and can be handed over today. A commercial decision, not
   an engineering one.
4. **Decide the artifact form** (see below). A plain-source wheel ships today.
5. **Detach the harness from a tenant.** `bench/` imports `integrations.atlanty.etl` and
   `spike.atlanty_retrieval_eval` for its golden set — the engine's quality gate depends on one
   customer's data. The fixture should move into `bench/`.

---

## Where things live now (2026-08-06)

| | |
|---|---|
| Engine | this repository — `service/` plus 5 infrastructure modules, built into `ramcrusher-engine` |
| Legal application | `github.com/dannyhill19xx/legal-appliance`, private, 49 commits of preserved history |
| What the customer receives | the application repository plus the engine wheel |
| What is withheld | `ramcrusher/` (18 of 23 modules), `bench/`, `spike/`, `docs/optimization/`, `research/` |

The application depends on the engine as a **versioned wheel, not a vendored copy**. A copy forks
the moment either side changes and puts engine source in the customer's tree, which is the outcome
this whole document exists to avoid. `tests/test_declared_dependencies.py` in the application
repository fails if `service/`, `ramcrusher/` or `calc/` ever appear inside it.

---

## How the engine stays ours — honestly ordered

The customer runs the software on their own hardware, offline, by design: that is the entire
sovereignty pitch. So they physically possess whatever is delivered, and the protections are about
**raising cost and defining rights**, not about making appropriation impossible.

1. **Licence.** The only measure that is actually enforceable, and the only one currently missing
   entirely. Engine proprietary; application under whatever the contract says.
2. **A narrow frozen API.** Fifteen names across nine modules (see the correction above). It is what
   makes an opaque artifact practical at all, and it lets the engine's internals change without
   touching the customer's app. Now that the app is a separate repository pinned to
   `ramcrusher-engine==0.1.*`, renaming one of them breaks a build this repository never runs — so
   `test_the_engine_still_exports_everything_the_extracted_app_imports` imports and checks each one.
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
