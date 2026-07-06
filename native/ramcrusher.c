/* STUB native core implementing the coarse extern-C boundary (ramcrusher.h) that
 * the JVM SDK (jvm/) calls via Panama FFM. It proves the JVM<->native round-trip
 * end-to-end: rc_open/rc_ingest carry data IN, rc_answer carries a result OUT.
 *
 * This is a STUB, not a real engine: rc_answer does a trivial "retrieval" (returns
 * the first digit-run in the ingested corpus) instead of running an LLM. The real
 * core would run the paged-KV kernel (ramcrusher_kv.c) + a llama.cpp model. Build
 * with native/build.sh (adds ramcrusher.c). */
#include "ramcrusher.h"
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef _WIN32
#define RC_EXPORT __declspec(dllexport)
#else
#define RC_EXPORT __attribute__((visibility("default")))
#endif

struct rc_ctx { char *text; size_t len, cap; int k; };

RC_EXPORT rc_ctx *rc_open(const char *model_path, long budget_bytes, int k) {
    (void)model_path; (void)budget_bytes;
    rc_ctx *c = (rc_ctx *)calloc(1, sizeof(rc_ctx));
    c->k = k; c->cap = 1024; c->text = (char *)malloc(c->cap); c->text[0] = 0; c->len = 0;
    return c;
}

RC_EXPORT int rc_ingest(rc_ctx *c, const char *text) {
    size_t n = strlen(text);
    if (c->len + n + 1 > c->cap) { c->cap = (c->len + n + 1) * 2; c->text = (char *)realloc(c->text, c->cap); }
    memcpy(c->text + c->len, text, n + 1);
    c->len += n;
    return 0;
}

RC_EXPORT int rc_answer(rc_ctx *c, const char *query, char *out, int out_cap) {
    (void)query;                                   /* stub: ignore the query */
    const char *p = c->text;
    while (*p && !isdigit((unsigned char)*p)) p++;  /* first digit-run = "the code" */
    const char *s = p;
    while (*p && isdigit((unsigned char)*p)) p++;
    int n = (int)(p - s);
    if (n <= 0) { const char *nf = "not found"; n = (int)strlen(nf);
                  if (n >= out_cap) n = out_cap - 1; memcpy(out, nf, n); out[n] = 0; return n; }
    if (n >= out_cap) n = out_cap - 1;
    memcpy(out, s, n); out[n] = 0;
    return n;
}

RC_EXPORT void rc_close(rc_ctx *c) { if (c) { free(c->text); free(c); } }
