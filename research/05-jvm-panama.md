<!-- Generated from deep-research workflow. Adversarial verification: {'CONFIRMED': 11, 'REVISED': 1}. -->
## Feasibility note: a "native hot-path core + JVM orchestration/DX layer" split for a long-context LLM memory manager on CPU-first hardware

*Scope: whether to build the LLM inference/memory hot path in a native library (llama.cpp / ggml-style C/C++ SIMD kernels) and drive it from a JVM framework via the Foreign Function & Memory (FFM) API, versus writing the whole stack in C++/Rust. Verified July 2026 against JDK 25 (current LTS) docs and OpenJDK JEPs.*

### TL;DR verdict

The split is **architecturally sound and, as of JDK 22+, well-supported by first-class platform APIs** — provided you respect one hard rule: the JVM must never sit on the per-token hot path. FFM (JEP 454, final in JDK 22) gives you zero-copy off-heap buffers, deterministic deallocation, and JIT-optimizable native calls that match or slightly beat JNI [1]. The mature off-heap patterns from Chronicle, Ignite, and Hazelcast prove the "GC-invisible native memory managed from Java" model works at terabyte scale in production [10][11][12]. The real risks are not showstoppers but discipline problems: boundary-crossing/callback overhead, shared-`Arena` close cost, non-deterministic automatic-arena cleanup, native-crash debuggability, and the fact that **the JVM does not NUMA-place your off-heap memory for you**. You go all-C++/Rust when the *orchestration itself* is on the per-token critical path, when you need fine-grained NUMA/allocator control, or when you don't need the JVM ecosystem/DX at all.

---

### 0. The premise: what "CPU-first" actually stresses

Single-user autoregressive **decode is memory-bandwidth-bound, not compute-bound**: each generated token streams the full (quantized) weight set from RAM with very low arithmetic intensity, so throughput is capped by DRAM bandwidth rather than FLOPs [14][15]. Two consequences that shape the whole architecture:

- Adding cores yields diminishing returns once bandwidth saturates. On Arm CPUs, decode (batch=1) at high thread counts is memory-bound, and optimized GEMV kernels that help at low core counts give "no tangible improvement at 64 cores" over llama.cpp's reference Q4_0 kernel [15].
- Quantization is the primary throughput lever *because* it shrinks the bytes streamed per token; the most compressed llama.cpp formats yield the highest token-generation throughput, "consistent with quantization reducing memory bandwidth pressure and improving cache residency" [14].

So the job of a "memory manager" here is: allocate and **place** large contiguous buffers (quantized weights, KV cache for long contexts) close to the streaming cores, memory-map model files, avoid copies, avoid GC interference, and hand raw pointers to native SIMD kernels. That is exactly the workload an FFM + off-heap design targets — and exactly where a naive JVM design fails.

---

### 1. Java Panama / FFM API: current status

**Finalized in JDK 22** via **JEP 454** (delivered/closed 2024-01, GA March 2024), after two incubators (JEP 412 in JDK 17, JEP 419 in JDK 18) and three previews (JEP 424/434/442 in JDK 19/20/21) [1]. It lives in `java.lang.foreign` in the `java.base` module and is production API in JDK 25 [1][2]. JNI has existed since Java 1.1; JEP 454 states that with FFM "there is, in most cases, no longer any reason to use JNI," with narrow exceptions (native code reaching into the JVM to read/write Java fields or create objects) [1].

**Core types** (three groups) [1][2]:

| Concern | Types |
|---|---|
| Allocate/free off-heap memory | `MemorySegment`, `Arena`, `SegmentAllocator` |
| Describe/access structured memory | `MemoryLayout`, `VarHandle` |
| Call native functions | `Linker`, `SymbolLookup`, `FunctionDescriptor`, `MethodHandle` |

**MemorySegment / zero-copy off-heap.** A `MemorySegment` is a view over on- or off-heap memory that is *spatially bounded, temporally bounded, and (for confined arenas) thread-confined* [2][3]. Crucially for a native binding: **when a `MemorySegment` is passed to native code, FFM passes the base address (a pointer to the data), not the address of the Java object** [1][2]. For **off-heap** segments (allocated from an `Arena`, i.e. native `malloc`'d memory in the same address space) this is genuinely zero-copy — llama.cpp reads/writes the exact bytes. On-heap segments are different: they must be copied out, or exposed only via the restricted `critical(allowHeapAccess=true)` path (below). Design implication: allocate weight/KV buffers off-heap once and keep them there.

**Arena = deterministic, scoped deallocation.** `Arena` binds segment lifetime to a scope; "a memory segment allocated by an arena cannot be accessed after the arena has been closed," giving strong temporal safety [4]. Four kinds [4]:

| Arena | Bounded lifetime | Explicitly closeable | Multi-thread access | Notes |
|---|---|---|---|---|
| Global | No | No | Yes | Never freed; unbounded lifetime [4] |
| Automatic | Yes | No | Yes | Freed by **GC** when unreachable — *non-deterministic* [3][9] |
| Confined | Yes | Yes | No (owner thread only) | Cheapest to close; no synchronization [3][4] |
| Shared | Yes | Yes | Yes | Close is a **global synchronization** (see §3) [4][9] |

**Calling llama.cpp.** Load the library with `SymbolLookup.libraryLookup(path, arena)` (unloaded when that arena closes), get `Linker.nativeLinker()`, describe each C signature with `FunctionDescriptor`, build a `MethodHandle` downcall per function (`llama_decode`, `llama_tokenize`, …), and pass `Arena`-allocated `MemorySegment`s for contexts/token arrays/KV buffers [2]. FFM's foreign-function support is "completely expressed in terms of Java code; no intermediate native code is required" [1]. The **jextract** tool mechanically generates these bindings from `llama.h` headers, eliminating hand-written boilerplate; match jextract version to JDK version [2].

**Performance profile.** Downcall `MethodHandle`s are first-class objects the JIT can inline and specialize (signature-polymorphic, box-free for primitives), unlike opaque JNI stubs; the JVM can emit an assembly stub for hot downcall handles [1][2]. Reported microbenchmarks (secondary, and strongly JDK-version-dependent — JDK 24 improved FFM without API changes) put a call-only downcall around ~50 ns vs ~57 ns for JNI, with larger FFM wins on string/data conversion; treat these as ballpark, not spec [17]. For truly trivial, non-blocking, no-callback functions, `Linker.Option.critical(allowHeapAccess)` hints at extra optimizations — but the Javadoc is explicit: a critical function "has an extremely short running time in all cases … and does not call back into Java," and using it on non-critical functions risks "loss of performance or JVM crashes" [5]. **`critical()` is therefore unusable for a long-running `llama_decode`** — do not reach for it to shave nanoseconds off a call that runs for milliseconds.

**Integrity/security (JEP 472, JDK 24).** FFM restricted operations (e.g. `libraryLookup`, `downcallHandle`) emit a runtime warning unless enabled; JEP 472 aligns JNI to the same model ("integrity by default") [6]. You grant access with `--enable-native-access=<module>|ALL-UNNAMED`; `--illegal-native-access=warn` is the JDK 24 default and `deny` (throwing `IllegalCallerException`) will become default in a future release [6]. Best practice is to put the binding JAR on the *module path* and enable native access for that module only, rather than `ALL-UNNAMED` for the whole classpath [6]. A new tool, `jnativescan`, statically finds restricted-method/native-method usage [6].

---

### 2. Off-heap memory, NUMA, mmap, and keeping GC out of the hot path

**Why off-heap at all.** GC cost scales badly with live-object count (many collectors run in time roughly proportional to the square of surviving objects), which caps practical on-heap map/buffer sizes; moving data off-heap makes it invisible to the collector and lets capacity approach disk size [12]. This is the same reasoning that motivates FFM's off-heap segments for weights/KV cache.

**How the mature JVM off-heap frameworks do it today:**

| System | Mechanism | GC posture | Persistence / IPC |
|---|---|---|---|
| **Chronicle** (Map/Queue) | Direct off-heap memory + memory-mapped files; flyweight `BytesMarshallable` serialization decodes bytes into reused mutable objects | Data never seen by GC; object pooling to minimize allocation | mmap files enable persistence and cross-JVM sharing (~40 ns cross-process read reported) [12] |
| **Apache Ignite** | Page-based "durable memory": fixed-size pages in preallocated off-heap regions ("data regions"), B+-tree indexes and free lists in pages; same binary layout in RAM and on disk | Off-heap regions "prevent Java heap utilization … helping to avoid long GC pauses"; default region up to 20% of node RAM | Native persistence via WAL + checkpointing of dirty pages [10] |
| **Hazelcast** | High-Density Memory Store: `NATIVE` in-memory format, off-heap binary; `POOLED` buddy allocator (4 MB default page, power-of-two chunks, never returns blocks to OS) | Stores data off-heap to "overcome the limitation of garbage collection"; recommends ≤16 GB heap (≤8 GB with HD) and equal min/max heap | Enterprise feature; note NATIVE must be deserialized before query [11] |

The common playbook — **preallocated, self-managed off-heap regions + fixed-size pages/pools + reused flyweight objects + a deliberately small JVM heap** — maps directly onto an FFM-based LLM memory manager. You would implement your own segment pool (FFM provides no built-in pool [9]) and keep the heap tiny so GC pauses are structurally bounded.

**Memory-mapped model files.** `MemorySegment` supports `map()` over a `FileChannel`, so a multi-GB GGUF can be mmap'd and handed to native kernels without a read-into-heap copy [3] — the same technique llama.cpp uses natively and that Chronicle/Ignite rely on for persistence [10][12].

**NUMA — the important honest caveat.** The JVM's NUMA support is about the **Java heap**, not your off-heap segments:
- `-XX:+UseNUMA` (Parallel GC since Java SE 6u2; G1 via **JEP 345** in JDK 14; ZGC on by default) spreads/first-touches *heap* regions per NUMA node so a thread's short-lived allocations are node-local [7][8]. Reported gains for G1 on a 512 GB heap across 4 nodes: Max-jOPS +20.64%, Critical-jOPS +9.52%; benefits vanish if the heap fits one node [16]. G1's old generation is *not* NUMA-aware [7].
- **None of this places FFM off-heap memory.** Off-heap segments come from native allocation and are placed by the OS first-touch policy of whichever thread touches them first. For NUMA-local weight streaming you must control placement yourself — thread pinning + first-touch, `numactl`/`libnuma`, or replicating weights per socket — none of which the JVM does for you. This is a genuine argument in favor of a native core that owns placement.

**Keeping GC off the hot path.** Three levers, all supported: (1) hold weights/KV/scratch off-heap so the collector never scans them [10][11][12]; (2) a thread executing a native downcall is treated by HotSpot as *already at a safepoint*, so a **long-running `llama_decode` does not block GC** — the thread only re-synchronizes when it returns to Java [18]; (3) keep the JVM heap small so any pause is short. Residual safepoint overhead is tiny (a safepoint/handshake poll is ~half a CPU cycle, occasionally visible in tight loops) and not a decode-throughput factor [13]. **But** avoid the automatic arena for hot buffers: its segments are freed only when the GC notices unreachability, i.e. non-deterministically [9] — use confined/shared arenas with explicit `close()` for predictable lifetime.

---

### 3. Verdict and concrete failure modes

**Verdict: sound.** A native SIMD/kernel core (llama.cpp/ggml) that owns the per-token math and buffer placement, wrapped by a JVM framework that provides orchestration, batching, request lifecycle, observability, and developer ergonomics, is a legitimate architecture on JDK 22+. The platform now offers the primitives (zero-copy off-heap, scoped deallocation, JIT-optimized downcalls, mmap) as *finalized* API rather than `sun.misc.Unsafe` hacks [1][2][4]. The failure modes are known and avoidable:

1. **Boundary/marshalling overhead & the callback anti-pattern.** Each Java↔native crossing costs order tens of ns; that's negligible amortized over a millisecond-scale `llama_decode`, but catastrophic if you cross per-element. Keep loops in native code; make calls coarse-grained; never route a hot per-token callback back into Java (a documented anti-pattern where boundary crossings dominate) [17]. **Mitigation: one downcall per decode step, not per tensor op.**

2. **Shared-`Arena` close cost.** Closing a *shared* arena "atomically invalidate[s] the segments," but "an expensive synchronization operation is needed to detect and cancel pending concurrent access operations" — effectively a JVM-wide handshake/safepoint-class coordination [9], whose cost "varies based on the number of threads that have access" [4]. Churning a shared arena per request/token will show up as jitter. **Mitigation: prefer confined arenas (no synchronization [3]), or pool long-lived shared arenas and reuse segments.**

3. **GC pauses — only if you invite them.** If large state stays off-heap, the collector can't pause on it [10][11][12]. Pauses reappear if you (a) keep big buffers on-heap, (b) allocate churny wrapper objects per token, or (c) rely on the automatic arena's non-deterministic cleanup [9]. **Mitigation: tiny heap, off-heap buffers, flyweight/reused objects (the Chronicle pattern) [12].**

4. **Safepoint / long native calls.** Generally a non-issue: native-executing threads are at a safepoint and don't stall GC [18]. Two traps: do **not** mark a long decode `critical()` (it must be "extremely short" and non-blocking or risk JVM crash) [5]; and if you ever drop to JNI, avoid `GetPrimitiveArrayCritical`-style critical sections, which pin the heap and *do* block GC [18].

5. **Debugging FFM is harder than pure Java.** Mismatched `FunctionDescriptor`s, bad pointers, or use-after-free surface as **native segfaults / silent memory corruption**, not Java exceptions — the docs warn restricted methods "can crash the JVM and may silently result in memory corruption" [2]. You debug across two toolchains (JVM + native, gdb/lldb + core dumps). Shared-arena use-after-free (another thread closes the arena mid-downcall) can crash or corrupt [2]. **Mitigation: jextract-generated bindings, `jnativescan` in CI [6], confined arenas by default, and disciplined lifetime ownership.**

6. **NUMA placement is your responsibility** for off-heap memory (§2) — the JVM won't do it.

**When to write the whole thing in C++/Rust instead:**
- The **orchestration is itself on the per-token hot path** (custom KV-cache paging, speculative decode scheduling, per-layer allocator decisions) — every such decision would be a boundary crossing, negating the split.
- You need **fine-grained control the JVM abstracts away**: custom NUMA-aware allocators, huge-page/`mmap` flags, thread pinning, `io_uring`, and hard tail-latency SLOs where even ~half-cycle safepoint polls and GC scheduling are unacceptable.
- **Memory safety without a GC and without JVM startup/footprint** is a hard requirement (edge/embedded, tiny containers) — **Rust** gives the safety story that FFM explicitly does *not* for the native side, with no runtime.
- You get **no value from the JVM ecosystem/DX** (Spring, existing Java services, JFR, hotswap, the library corpus). The entire justification for the split is that DX/orchestration value; absent it, the split only adds a boundary and a second toolchain.

Conversely, **keep the JVM layer** when the win is developer velocity, integration with an existing Java/Kotlin service mesh, rich observability (JFR events like `jdk.NativeLibraryLoad`/`Unload` [6]), and when native work is coarse-grained enough that boundary overhead amortizes to zero.

---

### Calibration: established vs contested vs unknown

- **Established (primary docs):** FFM is final in JDK 22 [1]; arena semantics and the four kinds [4]; shared-arena close needs expensive synchronization [9]; `critical()` constraints [5]; JEP 472 native-access restriction path [6]; JVM NUMA is heap-only [7][8]; native calls run at a safepoint and don't block GC [18]; decode is memory-bandwidth-bound [14][15]; off-heap frameworks eliminate GC-visible large state [10][11][12].
- **Contested / version-sensitive:** exact FFM-vs-JNI nanosecond deltas — they swing with JDK version (JDK 24 improved FFM) and benchmark; use only as order-of-magnitude [17]. Specific tokens/s figures for CPU inference are hardware/quant-specific and mostly from secondary writeups.
- **Unknown / not found in primary sources:** no official Oracle guidance on FFM binding patterns *specifically for LLM inference*; no primary benchmark of a full "FFM→llama.cpp" long-context memory manager under sustained NUMA load — this would need to be spiked and measured before committing.

---

## ⚠️ Post-verification corrections
Adversarial fact-check flagged the following claims. Treat the corrected statements below as authoritative over the body text above.

- **[REVISED]** FFM restricted methods can crash the JVM or silently corrupt memory if misused, making the native side unsafe to debug (native segfaults across two toolchains), which is why memory-safety-without-GC requirements favor writing the hot path in Rust/C++.
  - **Correction:** FFM restricted methods can indeed crash the JVM or silently corrupt memory if misused (an accurate safety fact). But the 'two toolchains' segfault difficulty is a JNI limitation that FFM reduces (FFM needs no separate C toolchain), and the recommendation to write the hot path in Rust/C++ for memory-safety-without-GC is an editorial engineering judgment rather than a claim supported by any primary source.
  - *Evidence:* The factual core is well-supported: JEP 454/472 and the FFM docs confirm restricted methods can cause JVM crashes or silent memory corruption (e.g., dereferencing freed memory from a prematurely closed shared arena). However, the 'across two toolchains' framing is imprecise: JEP 454 cites the multiple-toolchain burden as a JNI drawback that FFM was specifically designed to eliminate (pure Java, no C header/compiler), so it is not an FFM debugging problem. The concluding 'favor Rust/C++' is an unsourced design/engineering opinion, not a primary-source fact.

---

## Sources (this note)

[1] JEP 454: Foreign Function & Memory API — https://openjdk.org/jeps/454 (primary) — FFM finalized in JDK 22; incubator/preview history; core type groups; MemorySegment passes base address; FFM replaces JNI for most uses.
[2] Foreign Function and Memory API — Oracle JDK 25 Core Libraries Guide — https://docs.oracle.com/en/java/javase/25/core/foreign-function-and-memory-api.html (primary) — FFM purpose; restricted methods can crash JVM / corrupt memory; downcall/jextract workflow; libraryLookup ties library to arena.
[3] Memory Segments and Arenas — Oracle JDK 25 Core Libraries Guide — https://docs.oracle.com/en/java/javase/25/core/memory-segments-and-arenas.html (primary) — MemorySegment spatial/temporal/thread bounds; confined vs shared vs automatic vs global arena semantics; mmap via MemorySegment.map.
[4] Arena (java.lang.foreign) — Oracle JDK 25 API Javadoc — https://docs.oracle.com/en/java/javase/25/docs/api/java.base/java/lang/foreign/Arena.html (primary) — Arena characteristics table (lifetime/closeable/multi-thread); temporal safety guarantee; cost varies with number of accessing threads; trade breadth-of-access vs timeliness of deallocation.
[5] Linker.Option (java.lang.foreign) — Oracle JDK 25 API Javadoc — https://docs.oracle.com/en/java/javase/25/docs/api/java.base/java/lang/foreign/Linker.Option.html (primary) — critical() requires extremely short, non-callback functions; allowHeapAccess semantics; misuse risks performance loss or JVM crash.
[6] JEP 472: Prepare to Restrict the Use of JNI — https://openjdk.org/jeps/472 (primary) — Integrity-by-default; restricted native-access for JNI and FFM in JDK 24; --enable-native-access and --illegal-native-access modes; module-path best practice; jnativescan; JFR NativeLibraryLoad/Unload events.
[7] JEP 345: NUMA-Aware Memory Allocation for G1 — https://openjdk.org/jeps/345 (primary) — G1 NUMA-aware heap allocation added in JDK 14; UseNUMA behavior; young-gen only, old gen not NUMA-aware.
[8] ZGC — OpenJDK Wiki — https://wiki.openjdk.org/spaces/zgc/pages/34668579/Main (primary) — ZGC is NUMA-aware and enabled by default; can be overridden with -XX:+/-UseNUMA.
[9] panama-foreign: doc/panama_memaccess.md (OpenJDK) — https://github.com/openjdk/panama-foreign/blob/foreign-memaccess+abi/doc/panama_memaccess.md (primary) — Closing a shared arena atomically invalidates segments but needs an expensive synchronization to cancel pending concurrent access; automatic arena deallocation is non-deterministic; no built-in memory pool.
[10] Memory Architecture — Apache Ignite Documentation — https://ignite.apache.org/docs/latest/memory-architecture (primary) — Page-based off-heap durable memory in preallocated regions to avoid long GC pauses; default data region up to 20% of node RAM; same binary layout in RAM and disk; WAL/checkpointing.
[11] High-Density Memory Store — Hazelcast Documentation (5.6) — https://docs.hazelcast.com/hazelcast/5.6/storage/high-density-memory (primary) — NATIVE off-heap binary store to overcome GC limits; POOLED buddy allocator with 4 MB default page; heap-size recommendations (≤16 GB, ≤8 GB with HD).
[12] Garbage Reduction the Chronicle Way — Chronicle Software — https://chronicle.software/garbage-reduction-the-chronicle-way/ (primary) — Off-heap direct memory + memory-mapped files keep data invisible to GC; flyweight/object-pool serialization; GC cost scales with live-object count; cross-process reads ~40 ns.
[13] JVM Anatomy Quark #22: Safepoint Polls — Aleksey Shipilëv — https://shipilev.net/jvm/anatomy-quarks/22-safepoint-polls/ (secondary) — Safepoint poll and thread-local handshake each cost ~half a CPU cycle; visible on hot path in tight loops (~+0.2 ns).
[14] Which Quantization Should I Use? A Unified Evaluation of llama.cpp Quantization on Llama-3.1-8B (arXiv 2601.14277) — https://arxiv.org/html/2601.14277v1 (primary) — CPU token-generation is bandwidth-limited; lower-bit quantization yields highest tg throughput, consistent with reduced memory-bandwidth pressure and better cache residency.
[15] Highly Optimized Kernels and Fine-Grained Codebooks for LLM Inference on Arm CPUs (arXiv 2501.00032) — https://arxiv.org/pdf/2501.00032 (primary) — Batch-1 decode at high thread counts is memory-bound; optimized GEMV kernels give no tangible improvement over reference Q4_0 at 64 cores.
[16] NUMA-Aware Memory Allocation for G1 GC — Sangheon Kim (JEP 345 implementer) — https://sangheon.github.io/2020/11/03/g1-numa.html (secondary) — Reported G1 UseNUMA gains on 512 GB heap / 4 NUMA nodes: Max-jOPS +20.64%, Critical-jOPS +9.52%; no benefit when heap fits one node.
[17] FFM API vs JNI: Straight Talk from the Field — A. Golmoradi (aggregating zakgof/Minborg JMH benchmarks) — https://amirgolmoradi.medium.com/foreign-function-memory-api-ffm-api-vs-jni-straight-talk-from-the-field-d145116659ed (secondary) — Reported microbenchmarks: FFM downcall ~50 ns vs JNI ~57 ns, larger FFM wins on string conversion; strongly JDK-version-dependent; callback-in-hot-loop anti-pattern.
[18] An example of JNI call and GC/Safepoint interaction (rednaxelafx gist) + mechanical-sympathy discussion — https://gist.github.com/rednaxelafx/1315822 (secondary) — A thread in a JNI/native call is treated as at a safepoint and does not block GC; only JNI critical sections pin the heap and delay GC.
