/* RAM Crusher native kernel — query-aware sparse attention over a paged KV cache.
 *
 * This is the C implementation of the validated Python prototype (ramcrusher/
 * kvpages.py): split KV into pages, score each page's criticality vs the query
 * via a cheap per-page key bound (Quest), and attend over only the top-k pages.
 * It is the novel hot-path kernel; wiring it into llama.cpp's attention graph is
 * the follow-on (docs/superpowers/specs/native-kv-offload.md). Standalone +
 * parity-tested against the Python reference (tests/test_native_kv.py).
 */
#ifndef RAMCRUSHER_KV_H
#define RAMCRUSHER_KV_H

#ifdef _WIN32
#define RC_API __declspec(dllexport)
#else
#define RC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rc_kv rc_kv;

/* Build a paged KV cache from row-major K,V (each n_tokens*d). Copies the data
 * and precomputes per-page key min/max bounds. */
RC_API rc_kv *rc_kv_create(const float *K, const float *V,
                           int n_tokens, int d, int page_size);
RC_API void rc_kv_free(rc_kv *kv);
RC_API int rc_kv_npages(const rc_kv *kv);

/* Per-page Quest criticality upper bound for query q (d floats) -> out[n_pages]. */
RC_API void rc_criticality(const rc_kv *kv, const float *q, float *out);

/* Top-k page indices by criticality, sorted ascending. Returns count (<=k). */
RC_API int rc_topk_pages(const rc_kv *kv, const float *q, int k, int *out);

/* Attention over an explicit list of pages -> out[d]. */
RC_API void rc_attend_pages(const rc_kv *kv, const float *q,
                            const int *pages, int n_pages, float *out);

/* Attention over the top-k query-critical pages -> out[d]. */
RC_API void rc_attend_topk(const rc_kv *kv, const float *q, int k, float *out);

/* Attention over the whole cache (reference) -> out[d]. */
RC_API void rc_attend_full(const rc_kv *kv, const float *q, float *out);

#ifdef __cplusplus
}
#endif

#endif /* RAMCRUSHER_KV_H */
