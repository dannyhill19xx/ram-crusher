package ai.ramcrusher;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

/**
 * JVM control-plane binding to the native RAM Crusher core (libramcrusher) via
 * the Foreign Function & Memory API (Panama, JDK 22+). The native side owns the
 * memory-bound hot path (attention/KV/decode) and keeps weights + KV off-heap;
 * the JVM owns orchestration and the {@link ContextStore} DX across a COARSE
 * boundary (one call does a whole answer). See jvm/README.md for the rules.
 */
public final class RamCrusher implements AutoCloseable {

    private static final Linker LINKER = Linker.nativeLinker();

    // Long-lived arena owning the native context's lifetime; GC never scans it.
    private final Arena arena = Arena.ofShared();
    private final MemorySegment ctx;
    private final MethodHandle rcIngest;
    private final MethodHandle rcAnswer;
    private final MethodHandle rcClose;

    public RamCrusher(String modelPath, long budgetBytes, int k) {
        // -Drc.lib=/abs/path/to/ramcrusher.dll (default: resolve "ramcrusher" via the OS loader)
        String rcLib = System.getProperty("rc.lib", System.mapLibraryName("ramcrusher"));
        SymbolLookup lib = SymbolLookup.libraryLookup(rcLib, arena);
        MethodHandle rcOpen = LINKER.downcallHandle(lib.find("rc_open").orElseThrow(),
                FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG, JAVA_INT));
        rcIngest = LINKER.downcallHandle(lib.find("rc_ingest").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
        // COARSE, blocking call: retrieve -> [1] budget -> [2] select -> [3a] decode many tokens.
        // Deliberately NOT Linker.Option.isTrivial(): it blocks and must let the JVM reach safepoints.
        rcAnswer = LINKER.downcallHandle(lib.find("rc_answer").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_INT));
        rcClose = LINKER.downcallHandle(lib.find("rc_close").orElseThrow(),
                FunctionDescriptor.ofVoid(ADDRESS));
        try {
            MemorySegment mp = arena.allocateFrom(modelPath);   // NUL-terminated UTF-8, off-heap
            this.ctx = (MemorySegment) rcOpen.invoke(mp, budgetBytes, k);
        } catch (Throwable t) {
            throw new RuntimeException("rc_open failed", t);
        }
    }

    /** [3b] Chunk + index a document into the store (may spill to NVMe under the budget). */
    public void ingest(String text) {
        try (Arena call = Arena.ofConfined()) {                 // per-call scratch, freed deterministically
            int rc = (int) rcIngest.invoke(ctx, call.allocateFrom(text));
            if (rc != 0) throw new RuntimeException("rc_ingest returned " + rc);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    /** Retrieve -> budget-cap -> select -> decode, entirely in the native core; returns the answer. */
    public String answer(String query) {
        try (Arena call = Arena.ofConfined()) {
            MemorySegment q = call.allocateFrom(query);
            MemorySegment out = call.allocate(8192);            // answer buffer (bounds-checked)
            int n = (int) rcAnswer.invoke(ctx, q, out, (int) out.byteSize());
            if (n < 0) throw new RuntimeException("rc_answer returned " + n);
            return out.getString(0);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    @Override
    public void close() {
        try {
            rcClose.invoke(ctx);
        } catch (Throwable ignored) {
        }
        arena.close();                                          // frees all off-heap it owns
    }
}
