/* RAM Crusher — coarse extern-C boundary the JVM (Panama FFM) calls into.
 *
 * The native core implements the four layers ([3b] semantic store, [1] tiered
 * never-swap budget, [2] query-aware selection, [3a] compute). Weights + KV live
 * off-heap / mmap'd, invisible to the JVM GC. Calls are COARSE (a whole answer)
 * to amortize the FFM boundary — never per-token. See ARCHITECTURE.md.
 *
 * NOTE: the novel hot-path kernel (paged-KV query-aware top-k selection) is
 * already implemented and parity-tested in ramcrusher_kv.{h,c} (build.sh); this
 * rc_* API is the higher-level context boundary that a full native core (which
 * also wires in a llama.cpp-style model) would expose.
 */
#ifndef RAMCRUSHER_H
#define RAMCRUSHER_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rc_ctx rc_ctx;

/* Open a context over a model, under a RAM budget (0 = auto) and top-k fan-out.
 * Loads/mmaps weights off-heap; sets up the tiered store + never-swap guard. */
rc_ctx *rc_open(const char *model_path, long budget_bytes, int k);

/* [3b] Chunk + index a document. Returns 0 on success. May spill to NVMe. */
int rc_ingest(rc_ctx *ctx, const char *text);

/* One coarse step: retrieve -> [1] budget-cap -> [2] top-k page/chunk select ->
 * [3a] decode. Writes a NUL-terminated answer into out (<= out_cap). Returns the
 * answer length, or <0 on error. This is the call the JVM downcalls into. */
int rc_answer(rc_ctx *ctx, const char *query, char *out, int out_cap);

void rc_close(rc_ctx *ctx);

#ifdef __cplusplus
}
#endif

#endif /* RAMCRUSHER_H */
