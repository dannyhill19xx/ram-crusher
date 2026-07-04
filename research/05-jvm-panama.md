<!-- Generated from deep-research workflow. Adversarial verification: {'CONFIRMED': 10, 'REVISED': 2}. -->
## Feasibility note: a "native hot path + JVM orchestration/SDK" split for a long-context, CPU-first LLM memory manager

*Scope: whether to build the memory-heavy inference core in native code (llama.cpp-style C/C++) and wrap/orchestrate it from the JVM via the Foreign Function & Memory (FFM) API, versus writing the whole thing in C++/Rust. Currency verified as of 2026-07: FFM has been GA since JDK 22 (March 2024); JDK 25 is the current LTS.*

---

### TL;DR verdict

The split is **architecturally sound, and it is already how the credible JVM-side projects do it** — provided the boundary is drawn *coarsely*. Put the tight tensor/decode loops and the large buffers (model weights, KV cache) on the native side and in off-heap/mmap'd memory that the GC never scans; use the JVM only for the control plane (scheduling, batching, request lifecycle, API surface, observability, plugin DX) and for owning the *lifecycle* of the off-heap memory via `Arena`. FFM (Project Panama) makes this call cheap and much safer than JNI. The split *fails* when the boundary is fine-grained (per-tensor-op calls), when you misuse the `critical` downcall option and stall safepoints, or when you let hot data live on the Java heap. If your hot path is inherently chatty across the boundary, or you need a tiny-RSS single static binary on very cheap hardware, write the whole thing in C++/Rust.

---

### 1. Why the workload shape drives the architecture

CPU-first long-context inference is dominated by **memory movement, not FLOPs**, during the phase that matters for latency. The roofline analysis of LLM inference states plainly that "during the prefill stage, the majority of computations are compute-bound... Conversely, in the decode stage, all computations are memory-bound, resulting in performance significantly below the computational capacity" [8]. On commodity CPUs, whose DRAM bandwidth is far below GPU HBM, per-token decode is bandwidth-bound: each step streams the weights (and per-layer KV cache) through the cores once [7][8].

At long context the **KV cache becomes the dominant memory object** the manager exists to handle: KVQuant notes "KV cache activations surface as the dominant contributor to memory consumption during inference" and targets contexts up to 1M tokens on a single A100-80GB (10M on 8 GPUs) [7]; the roofline survey shows that for Llama-2-13B beyond ~50k tokens "the KV cache takes most of the memory" [8].

Two design consequences fall out of this and they are exactly what the proposed split is good at:

1. The hot path (matmul/attention/decode) must be native and cache/SIMD-optimized — this is what llama.cpp already is. The JVM must not touch it per element.
2. The big buffers (weights, KV cache) must live **off-heap / memory-mapped**, so the garbage collector never scans them and never pauses proportionally to their size. A multi-GB KV cache on the Java heap would be pathological for GC.

---

### 2. Java FFM / Panama: current status and the mechanics that matter here

**Status.** The Foreign Function & Memory API was **finalized as a permanent (non-preview) feature in JDK 22** via **JEP 454**, delivered March 2024 (the JBS entry is fix-version 22, resolved 2024-01-29) [1][2]. It went through two incubators (JEP 412 in JDK 17, JEP 419 in JDK 18) and three previews (JEP 424/434/442 in JDK 19/20/21) before finalization [1]. With JEP 454 the project position is that "in most cases, there is no longer any reason to use JNI"; JNI retains a niche only when native code must reach into JVM internals (read/write Java fields, create objects) [1]. This is a mature API in 2026, not a preview gamble.

**Off-heap memory: `MemorySegment` + `Arena`.** A `MemorySegment` is a bounded view over on- or off-heap memory with **spatial bounds** (out-of-range access throws `IndexOutOfBoundsException`, unlike raw JNI pointer arithmetic that segfaults the JVM) and **temporal bounds** enforced by an `Arena` [1]. Arenas are the zero-copy off-heap allocator with deterministic cleanup and are the right owner for weights/KV buffers:

| Arena | Lifetime / close | Thread access | Failure semantics |
|---|---|---|---|
| `ofConfined()` | manual (`close()`) | **owner thread only** | close from another thread → `WrongThreadException`; access after close → `IllegalStateException` [3] |
| `ofShared()` | manual (`close()`) | any thread | closeable by any thread; access after close → `IllegalStateException` [3] |
| `ofAuto()` | GC-managed | any thread | `close()` → `UnsupportedOperationException`; freed some time after unreachable [3] |
| `global()` | **never freed** | any thread | `close()` → `UnsupportedOperationException`; always accessible [3] |

For an LLM memory manager the natural mapping is: model weights in a long-lived shared or global arena (or mmap'd, below); per-session KV cache in a confined/shared arena tied to the session so teardown is deterministic. Zero-copy is real — the JVM hands the native `llama.cpp` context the segment's raw address; there is no per-token copy into the Java heap.

**Memory-mapped model files.** `FileChannel.map(MapMode, offset, size, Arena)` (JDK 22) returns a **mapped `MemorySegment`** whose address "denotes the physical address of the region of memory which backs the segment," with `force()` to persist read-write mappings [4]. This is the direct FFM analogue of what llama.cpp does with `mmap` on GGUF files — you can mmap weights once, share the pages across processes/threads, and let the OS page cache manage residency, all without the buffer ever entering the Java heap.

**Calling native libraries: `Linker`, downcalls/upcalls, `jextract`.** The FFM `Linker` turns a C function into a `MethodHandle` given a `FunctionDescriptor`; calls from Java→native are *downcalls*, native→Java callbacks are *upcalls* [1]. Because these are method handles, the JIT can inline and do "box-free invocation with primitive arguments," which is why FFM aims for "overhead comparable to, if not better than, JNI and `sun.misc.Unsafe`" [1][6]. For a large header like `llama.h`, the `jextract` tool parses the C headers and generates the binding layer, so you don't hand-write glue. Production reference implementations already exist on exactly this pattern (e.g. LlamaFFM and the Spring-oriented "mochallama", both JDK 22+, FFM over a thin extern-C bridge, no JNI) [9] — evidence the split is buildable today, not theoretical.

**Recent performance work (verify-currency).** FFM keeps getting faster without API changes: JDK 24 intrinsified the bulk `MemorySegment` operations `fill`/`copy`/`mismatch` (with a caveat that AArch64 has no `fill` intrinsic yet, so its threshold defaults to 1,024 bytes) [5]; JDK 25 added an `Unsafe::setMemory` intrinsic reported as a ~2.5x speedup for `MemorySegment::fill` [5]. Bulk memory ops are exactly what a KV-cache manager does, so this trend directly benefits the design.

---

### 3. Off-heap, NUMA, mmap, and keeping GC out of the hot path

#### 3.1 Off-heap on the JVM is a solved, battle-tested pattern

Three widely deployed systems already keep large working sets off the Java heap precisely to dodge GC — the same move this architecture needs:

- **Chronicle Map** stores entries off-heap in **memory-mapped files**, "does not generate garbage" on queries (object reuse + flyweights), can exceed physical RAM (the OS pages hot regions in on demand), and reports **~40 ns** cross-process update visibility since two JVMs mmap the same file [10][11]. Caveats it documents are exactly the ones an LLM buffer manager inherits: you size capacity **upfront**, and you must `close()` to release off-heap memory or risk a crash [11]. Chronicle's rationale is the standard one — GC cost scales with the number of live heap objects, so you keep bulk data off-heap [10].
- **Apache Ignite** "durable memory" is a **page-based off-heap** region model (fixed-size pages, B+-tree index pages, free lists), defaulting to up to 20% of RAM per data region, whose explicit purpose is that "regions are preallocated and managed by the database... which prevents Java heap utilization for storage needs... helping to avoid long garbage collection pauses" [12].
- **Hazelcast High-Density Memory Store** keeps data off-heap in binary form via a pooled allocator, documenting the core motivation bluntly: JVM GC "could cause your application to pause for tens of seconds (even minutes for really large heaps)... To avoid the GC delay, most JVMs are implemented with a maximum size of 4 to 8 GB" [13]. It sizes to ~75% of physical memory for data with ~25% fragmentation headroom, and warns that off-heap **metadata can push total committed memory above the configured limit** — a real risk in cgroup/Kubernetes memory-limited deployments [13].

Takeaway: the JVM ecosystem has a decade of production evidence that multi-GB off-heap working sets + mmap + explicit lifecycle is viable and fast. FFM `Arena`/`MemorySegment` is the modern, memory-safe successor to the `sun.misc.Unsafe`/`DirectByteBuffer` tricks these systems were built on.

#### 3.2 NUMA-awareness on the JVM (real but partial, and Linux-only)

Multi-socket CPU boxes are where NUMA bites, and for bandwidth-bound decode, remote-node memory access is a direct throughput tax. JVM support:

- **Parallel GC** has been NUMA-aware since a JDK 6 update; **G1** gained NUMA-aware allocation via **JEP 345 in JDK 14**; **ZGC** was designed NUMA-aware [14][15]. G1's policy preferentially allocates a mutator's new region on the NUMA node the thread is bound to [15].
- Limits to be honest about: G1's NUMA policy applies to the **young generation only** — not old gen, and humongous regions are excluded [15]. `-XX:+UseNUMA` is **off by default** (enabling it also enables `UseNUMAInterleaving`), and NUMA-aware allocation is a **Linux-only feature** requiring `libnuma` 2.0.x [15].

Crucially, JVM NUMA support governs the **Java heap**, which in this architecture is *not* where the big buffers live. For the off-heap KV cache/weights you control NUMA placement yourself: bind threads and use `numactl`/`libnuma`/`mbind` on the native side, or call those via FFM. So NUMA control is *available* but is your responsibility on the off-heap path — the JVM won't do it for you for `MemorySegment`-backed native memory.

#### 3.3 Keeping GC out of the hot path

Two complementary levers:

1. **Don't give GC anything to scan.** Weights and KV cache in off-heap/mmap'd `MemorySegment`s are invisible to the collector [10][12][13]. The only heap allocations on the hot path should be small, short-lived control objects — ideally none per token. This is the single most important discipline; get it wrong and no collector saves you.
2. **Pick a concurrent collector for the control plane.** Generational **ZGC** (JEP 439, GA in JDK 21; the default flavor when enabling ZGC since JDK 23) targets **sub-millisecond pauses independent of heap size** up to 16 TB, doing marking/relocation concurrently via colored pointers and load barriers [16][17]. Trade-offs to state honestly: ZGC does **not** use compressed oops (all references are 64-bit), reportedly raising memory use by an estimated ~15–30% versus G1, and concurrent GC costs throughput (reported ~5–15% vs G1) and needs heap headroom [17]. For a system whose bulk memory is off-heap, the Java heap is small anyway, so ZGC's memory overhead is on a small base — a good fit. If throughput on the control plane matters more than tail latency, G1 (NUMA-aware since JDK 14) is the conservative default [15].

---

### 4. Is the native-hot-path + JVM-orchestration split sound? Failure modes, and when to go all-native

**Where it is genuinely sound.** The boundary matches a real seam in the workload. The decode loop is a coarse-grained native call ("advance N tokens"), amortizing the crossing over lots of work; the JVM owns scheduling, batching, request lifecycle, the API/SDK surface, metrics, and — importantly — the *lifecycle* of the off-heap buffers via `Arena` (deterministic free on session close, spatial bounds checks catch binding bugs before they segfault) [1][3]. This buys you Java's DX/observability/ecosystem for the 95% of code that isn't the tensor kernel, without paying JNI's crash-prone glue or a per-token heap tax. It is the pattern real projects ship [9].

**Concrete failure modes (each is avoidable, but each is a foot-gun):**

- **Marshalling / boundary-frequency overhead.** FFM downcalls are cheap but not free; a normal downcall performs a Java→native **thread-state transition** each call [6]. If you architect fine-grained calls (per-tensor-op, per-layer), boundary cost and lost JIT inlining dominate and you lose to a pure-native loop. Mitigation: make the native call coarse (whole decode step / many tokens per call), pass pointers not copies.
- **Safepoint stalls from misusing `critical`.** FFM's `critical` linker option (renamed from `isTrivial` at finalization) **skips the thread-state transition** for speed — but the JVM then **cannot reach a safepoint while that call runs**, and the call "should not block" or upcall into the JVM; doing so is undefined behavior, and it cannot be combined with `captureCallState` [6]. If you mark a multi-millisecond `llama.cpp` decode call `critical` to shave overhead, you can **freeze every other JVM thread** waiting for a safepoint (GC, deopt, thread dumps) for the duration. Rule: `critical` is only for tiny, non-blocking, non-callback functions — never for the decode kernel.
- **GC pauses / heap leakage.** If any per-token allocation sneaks onto the heap (autoboxing, temporary arrays, logging), a large or high-churn heap reintroduces the pauses off-heap was meant to avoid [13]. This requires ongoing allocation-profiling discipline.
- **Debugging FFM.** A bug in the native library still crashes the whole JVM with a native `SIGSEGV`/`hs_err_pid` dump and a mixed Java+native stack, not a clean Java exception — FFM's bounds checks protect *your* segment accesses, not the native lib's internal ones [1]. Also, restricted (native-access) methods require `--enable-native-access` (or the `Enable-Native-Access` JAR manifest attribute); the platform is tightening this toward hard enforcement, so ops must plan the flag/manifest, and forgetting it surfaces as startup warnings/errors [1]. Tooling for stepping across the Java↔native boundary is weaker than either side alone.
- **Off-heap accounting.** Like Hazelcast's metadata caveat, your off-heap RSS is invisible to `-Xmx` and to naive container memory limits; you must budget and monitor it separately or get OOM-killed [13].

**When to skip the JVM and write the whole thing in C++/Rust instead:**

- The hot path is inherently **chatty across the boundary** and can't be batched into coarse calls — boundary cost would dominate.
- You need a **minimal-RSS, fast-start, single static binary** on very cheap/edge hardware where JVM baseline footprint and JIT warmup are unacceptable (the JVM's own memory/warmup overhead is real even when bulk data is off-heap).
- You need **full, fine-grained control** of NUMA pinning, huge pages, custom allocators, `io_uring`, or exotic mmap flags as first-class citizens and don't want to reach them through FFM.
- You want **one language / one toolchain / one debugger** across the entire stack and the orchestration layer is thin enough that Java's DX advantage doesn't pay for the boundary.
- The team can't sustain the discipline to keep the hot path native and the heap quiet — in which case the split's benefits evaporate and its foot-guns remain.

**Middle-ground data point:** a *pure-JVM* route also exists (e.g. Jlama uses the incubating Vector API/SIMD to do inference in Java, no native lib) [9], but that bets on the JVM auto-vectorizer matching hand-tuned native kernels and gives up the mature llama.cpp kernel ecosystem — generally the wrong trade for a bandwidth-bound CPU inference core in 2026.

---

### 5. Established vs. contested vs. unknown

- **Established:** FFM is final in JDK 22 and is the sanctioned JNI replacement [1]; `Arena`/`MemorySegment` give memory-safe, zero-copy, deterministic off-heap with mmap support [3][4]; off-heap-to-dodge-GC is proven at scale (Chronicle/Ignite/Hazelcast) [10][12][13]; decode is memory-bandwidth-bound and KV cache dominates at long context [7][8]; generational ZGC delivers sub-ms pauses [16].
- **Contested / workload-dependent:** exact FFM-vs-JNI-vs-pure-native call overhead (small and shrinking [5][6], but benchmark your own signatures); ZGC's ~15–30% memory and ~5–15% throughput figures are reported estimates, not guarantees [17]; whether coarse-call FFM matches all-native throughput for a *given* kernel needs measurement.
- **Unknown / must-verify-yourself:** NUMA placement quality for *off-heap* `MemorySegment` buffers under your thread model (the JVM's NUMA GC support doesn't cover them [15]); real off-heap RSS behavior under container limits; debugging ergonomics across the boundary for your team; behavior on non-Linux/ARM targets (NUMA is Linux-only [15]; some FFM intrinsics lag on AArch64 [5]).

**Recommendation:** the native-core + JVM-SDK split is a defensible, well-precedented architecture for a CPU-first LLM memory manager, *conditional on* a coarse boundary, off-heap/mmap'd weights and KV cache under `Arena` lifecycle, no `critical` on the decode call, no per-token heap allocation, and explicit off-heap + NUMA budgeting. Prototype the FFM boundary early and benchmark the decode downcall overhead against a pure-native baseline before committing; if the boundary can't be made coarse or RSS/warmup is unacceptable, go all-native.

---

## ⚠️ Post-verification corrections
Adversarial fact-check flagged the following claims. Treat the corrected statements below as authoritative over the body text above.

- **[REVISED]** The 'critical' downcall option (renamed from isTrivial at finalization) skips the Java-to-native thread-state transition so the JVM cannot reach a safepoint during the call, requires no blocking/upcall, and cannot be combined with captureCallState.
  - **Correction:** As of JDK 24+, captureCallState CAN be combined with critical(true) (heap access enabled); the capture buffer must be an aligned array (at least int[], not byte[]). The 'cannot be combined' statement is accurate only for JDK 22-23.
  - *Evidence:* OpenJDK JDK-8312523 confirms the isTrivial to critical rename at finalization; dev.java/panama docs confirm critical removes the thread-state transition (JVM cannot reach a safepoint during the call) and that the function must be extremely short and not call back into Java. BUT the 'cannot be combined with captureCallState' restriction was only true in JDK 22-23; OpenJDK JDK-8336768 / PR 22327 (integrated 3 Dec 2024, fix version JDK 24) explicitly lifted it.
- **[REVISED]** LLM decode is memory-bandwidth-bound while prefill is compute-bound, and the KV cache becomes the dominant memory consumer at long context (e.g., Llama-2-13B beyond roughly 50k tokens).
  - **Correction:** The crossover is earlier than stated: Llama-2-13B uses MHA (40 layers, 40 heads, head_dim 128), giving ~0.78 MB/token of FP16 KV cache, which equals the ~26 GB of FP16 weights at roughly 32-35k tokens (batch 1) — not 50k. By 50k the KV cache is already ~60% of total memory. With quantized weights the crossover is far earlier. The qualitative claim is sound; the specific token figure should be tightened.
  - *Evidence:* Multiple sources (Redis prefill-vs-decode, KVQuant, Anyscale) firmly confirm prefill is compute-bound, decode is memory-bandwidth-bound, and the KV cache overtakes weights at long context. But no primary source supports the specific '~50k tokens' crossover for Llama-2-13B, and documented crossovers for comparable models fall at 32K-64K.

---

## Sources (this note)

[1] JEP 454: Foreign Function & Memory API — https://openjdk.org/jeps/454 (primary) — FFM finalized in JDK 22; MemorySegment spatial bounds; Linker downcalls/upcalls; overhead goal vs JNI and sun.misc.Unsafe; JNI-replacement position; restricted methods / --enable-native-access and Enable-Native-Access manifest.
[2] JDK-8310626 / JEP 454 tracking entry (bugs.java.com) — https://bugs.java.com/bugdatabase/view_bug?bug_id=8310626 (primary) — JEP 454 status Delivered, fix version 22, submitted 2023-06-22, resolved 2024-01-29 (March 2024 delivery).
[3] Arena (Java SE 22 & JDK 22) Javadoc — https://docs.oracle.com/en/java/javase/22/docs/api/java.base/java/lang/foreign/Arena.html (primary) — Confined/shared/auto/global arena semantics: owner-thread confinement, WrongThreadException, IllegalStateException on access-after-close, UnsupportedOperationException on close() for auto/global.
[4] MemorySegment (Java SE 22 & JDK 22) Javadoc — https://docs.oracle.com/en/java/javase/22/docs/api/java.base/java/lang/foreign/MemorySegment.html (primary) — FileChannel.map(MapMode, offset, size, Arena) creates mapped MemorySegment; native segment address is the physical backing address; force() persists read-write mappings.
[5] panama-dev: 'Questions about the trivial downcall' (OpenJDK mailing list) — https://mail.openjdk.org/pipermail/panama-dev/2023-July/019512.html (primary) — Normal downcall transitions to native state allowing safepoints; critical/trivial call skips it and must not block or upcall (undefined behavior otherwise).
[6] JDK-8312523: Implementation of Foreign Function & Memory API — https://bugs.openjdk.org/browse/JDK-8312523 (primary) — isTrivial renamed to critical; disallowed combination of critical with captureCallState.
[7] Performance Improvements in JDK 24 - Inside.java — https://inside.java/2025/03/19/performance-improvements-in-jdk24/ (primary) — JDK 24 intrinsified MemorySegment fill/copy/mismatch; AArch64 lacks fill intrinsic so threshold defaults to 1,024 bytes.
[8] Performance Improvements in JDK 25 - Inside.java — https://inside.java/2025/10/20/jdk-25-performance-improvements/ (primary) — JDK 25 Unsafe::setMemory intrinsic gives reported ~2.5x speedup for MemorySegment::fill.
[9] JEP 345: NUMA-Aware Memory Allocation for G1 — https://openjdk.org/jeps/345 (primary) — NUMA-aware G1 allocation introduced in JDK 14; young-gen-only policy, humongous regions excluded.
[10] NUMA-Aware Memory Allocation for G1 GC (S. Kim, OpenJDK engineer) — https://sangheon.github.io/2020/11/03/g1-numa.html (secondary) — Parallel GC NUMA-aware since JDK 6; ZGC NUMA-aware; UseNUMA off by default (enables UseNUMAInterleaving); NUMA allocation Linux-only, needs libnuma 2.0.x.
[11] Chronicle-Map CM_Features.adoc + 'Garbage Reduction the Chronicle Way' (OpenHFT / Chronicle Software) — https://github.com/OpenHFT/Chronicle-Map/blob/ea/docs/CM_Features.adoc (primary) — Off-heap KV store, memory-mapped persistence, no garbage on queries, can exceed RAM, ~40 ns cross-process visibility, upfront sizing, close() to free, GC-cost-vs-live-objects rationale.
[12] Memory Architecture - Apache Ignite Documentation — https://ignite.apache.org/docs/latest/memory-architecture (primary) — Durable memory is page-based off-heap (default up to 20% RAM per data region), B+-tree index pages, free lists, explicitly to avoid long GC pauses.
[13] High-Density Memory Store - Hazelcast Documentation (5.6) — https://docs.hazelcast.com/hazelcast/5.6/storage/high-density-memory (primary) — Off-heap binary storage; GC on large heaps pauses tens of seconds so heaps often capped at 4-8 GB; pooled allocator; ~75% data / 25% headroom; metadata can exceed configured off-heap limit.
[14] Introducing Generational ZGC - Inside.java — https://inside.java/2023/11/28/gen-zgc-explainer/ (primary) — Generational ZGC (JEP 439) in JDK 21; sub-ms pauses independent of heap size; concurrent marking/relocation; minor/major cycles.
[15] The Ultimate 10 Years Java Garbage Collection Guide - foojay — https://foojay.io/today/the-ultimate-10-years-java-garbage-collection-guide-2016-2026-choosing-the-right-gc-for-every-workload/ (secondary) — ZGC sub-ms pauses to 16TB, generational default since JDK 23, no compressed oops; reported ~15-30% memory overhead and ~5-15% throughput cost vs G1 (estimates).
[16] KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization (arXiv 2401.18079) — https://arxiv.org/abs/2401.18079 (primary) — KV cache is the dominant memory contributor during inference; 1M context on single A100-80GB, 10M on 8-GPU system.
[17] LLM Inference Unveiled: Survey and Roofline Model Insights (arXiv 2402.16363) — https://arxiv.org/html/2402.16363v4 (primary) — Prefill compute-bound, decode memory-bound; KV cache takes most memory for Llama-2-13B beyond ~50k tokens.
[18] LlamaFFM: llama.cpp Java wrapper using Panama FFM (GitHub) — https://github.com/Utilitron/LlamaFFM (secondary) — Existence proof: production-style FFM (JDK 22+) binding to llama.cpp mapping llama_model/context/batch to MemorySegment, Arena-managed off-heap, no JNI.
