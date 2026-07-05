# RAM Crusher — JVM SDK (Panama FFM over a native core)

The original vision's delivery layer: a Java SDK where you annotate a class as a
`@ContextStore` and the framework wires it to the native RAM Crusher core under a
never-swap budget — "the app thinks it has 500 GB of context."

**Status — design skeleton, not compiled here.** This dev box has no JDK, and the
native `libramcrusher` (which implements the four layers — [3b] store, [1] tiered
budget, [2] selection, [3a] compute) is not built yet. These files are the
*contract and idiomatic shape* of the layer, grounded in the verified Panama
research ([../research/05-jvm-panama.md](../research/05-jvm-panama.md)). They
compile and run once a **JDK 22+** and the native lib exist.

## Why JVM here (and where it must NOT be)
Per [../FEASIBILITY.md](../FEASIBILITY.md) §6: the memory-bound hot path (attention/
KV/decode) is **native** (C/C++/Rust) with weights + KV **off-heap / mmap'd** so the
GC never scans them. The JVM owns the *control plane* — the `@ContextStore` API,
orchestration, retrieval wiring, observability — across a **coarse** FFM boundary.

## The discipline (from research/05, non-negotiable)
- **Coarse boundary:** one downcall does a whole `answer` (retrieve → [1] budget →
  [2] select → [3a] decode many tokens), amortizing the FFM crossing. Never per-token.
- **Off-heap via `Arena`:** weights/KV live in a shared `Arena` (or mmap'd via
  `FileChannel.map`), invisible to GC; per-request scratch in a confined `Arena`.
- **No `critical`/`isTrivial` on the decode call** — it blocks and must let the JVM
  reach safepoints (marking it critical would freeze every thread; see research/05).
- **`--enable-native-access`** required for the restricted FFM calls.
- **Budget off-heap RSS separately** — it's invisible to `-Xmx` and container limits.

## Files
- `src/main/java/ai/ramcrusher/ContextStore.java` — the `@ContextStore` annotation.
- `src/main/java/ai/ramcrusher/RamCrusher.java` — the FFM binding (Linker/Arena/MemorySegment) over `libramcrusher`.
- `src/main/java/ai/ramcrusher/Example.java` — usage.
- `../native/ramcrusher.h` — the coarse extern-C boundary the JVM calls.

## Build / run (once JDK 22+ and libramcrusher exist)
```bash
javac -d out $(find src -name '*.java')
java --enable-native-access=ALL-UNNAMED -Djava.library.path=native -cp out ai.ramcrusher.Example
```
