/* RAM Crusher native kernel — see ramcrusher_kv.h. Mirrors ramcrusher/kvpages.py. */
#include "ramcrusher_kv.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

struct rc_kv {
    int n_tokens, d, page_size, n_pages;
    float *K, *V;        /* n_tokens * d, row-major */
    float *kmin, *kmax;  /* n_pages * d */
};

int rc_kv_npages(const rc_kv *kv) { return kv->n_pages; }

rc_kv *rc_kv_create(const float *K, const float *V, int n_tokens, int d, int page_size) {
    rc_kv *kv = (rc_kv *)calloc(1, sizeof(rc_kv));
    kv->n_tokens = n_tokens; kv->d = d; kv->page_size = page_size;
    kv->n_pages = (n_tokens + page_size - 1) / page_size;
    size_t sz = (size_t)n_tokens * d * sizeof(float);
    kv->K = (float *)malloc(sz); memcpy(kv->K, K, sz);
    kv->V = (float *)malloc(sz); memcpy(kv->V, V, sz);
    kv->kmin = (float *)malloc((size_t)kv->n_pages * d * sizeof(float));
    kv->kmax = (float *)malloc((size_t)kv->n_pages * d * sizeof(float));
    for (int p = 0; p < kv->n_pages; p++) {
        for (int j = 0; j < d; j++) { kv->kmin[p*d+j] = FLT_MAX; kv->kmax[p*d+j] = -FLT_MAX; }
        int s = p * page_size, e = (p + 1) * page_size;
        if (e > n_tokens) e = n_tokens;
        for (int t = s; t < e; t++)
            for (int j = 0; j < d; j++) {
                float v = kv->K[(size_t)t*d+j];
                if (v < kv->kmin[p*d+j]) kv->kmin[p*d+j] = v;
                if (v > kv->kmax[p*d+j]) kv->kmax[p*d+j] = v;
            }
    }
    return kv;
}

void rc_kv_free(rc_kv *kv) {
    if (!kv) return;
    free(kv->K); free(kv->V); free(kv->kmin); free(kv->kmax); free(kv);
}

void rc_criticality(const rc_kv *kv, const float *q, float *out) {
    for (int p = 0; p < kv->n_pages; p++) {
        double s = 0.0;
        for (int j = 0; j < kv->d; j++) {
            float qj = q[j];
            s += qj >= 0.0f ? (double)qj * kv->kmax[p*kv->d+j]
                            : (double)qj * kv->kmin[p*kv->d+j];
        }
        out[p] = (float)s;
    }
}

int rc_topk_pages(const rc_kv *kv, const float *q, int k, int *out) {
    int np = kv->n_pages;
    float *est = (float *)malloc((size_t)np * sizeof(float));
    rc_criticality(kv, q, est);
    char *used = (char *)calloc(np, 1);
    int m = k < np ? k : np;
    for (int i = 0; i < m; i++) {                 /* select the m highest */
        int best = -1; float bv = -FLT_MAX;
        for (int p = 0; p < np; p++)
            if (!used[p] && est[p] > bv) { bv = est[p]; best = p; }
        used[best] = 1; out[i] = best;
    }
    for (int a = 0; a < m; a++)                    /* sort ascending (match Python) */
        for (int b = a + 1; b < m; b++)
            if (out[b] < out[a]) { int t = out[a]; out[a] = out[b]; out[b] = t; }
    free(est); free(used);
    return m;
}

void rc_attend_pages(const rc_kv *kv, const float *q,
                     const int *pages, int n_pages, float *out) {
    int d = kv->d;
    double maxs = -DBL_MAX;
    for (int pi = 0; pi < n_pages; pi++) {         /* pass 1: max score (stable softmax) */
        int p = pages[pi], s = p*kv->page_size, e = (p+1)*kv->page_size;
        if (e > kv->n_tokens) e = kv->n_tokens;
        for (int t = s; t < e; t++) {
            double sc = 0.0;
            for (int j = 0; j < d; j++) sc += (double)q[j] * kv->K[(size_t)t*d+j];
            if (sc > maxs) maxs = sc;
        }
    }
    double Z = 0.0;
    for (int j = 0; j < d; j++) out[j] = 0.0f;
    for (int pi = 0; pi < n_pages; pi++) {         /* pass 2: softmax-weighted sum of V */
        int p = pages[pi], s = p*kv->page_size, e = (p+1)*kv->page_size;
        if (e > kv->n_tokens) e = kv->n_tokens;
        for (int t = s; t < e; t++) {
            double sc = 0.0;
            for (int j = 0; j < d; j++) sc += (double)q[j] * kv->K[(size_t)t*d+j];
            double w = exp(sc - maxs); Z += w;
            for (int j = 0; j < d; j++) out[j] += (float)(w * kv->V[(size_t)t*d+j]);
        }
    }
    if (Z > 0.0) for (int j = 0; j < d; j++) out[j] = (float)(out[j] / Z);
}

void rc_attend_topk(const rc_kv *kv, const float *q, int k, float *out) {
    int cap = k < kv->n_pages ? k : kv->n_pages;
    int *pages = (int *)malloc((size_t)cap * sizeof(int));
    int m = rc_topk_pages(kv, q, k, pages);
    rc_attend_pages(kv, q, pages, m, out);
    free(pages);
}

void rc_attend_full(const rc_kv *kv, const float *q, float *out) {
    int np = kv->n_pages;
    int *all = (int *)malloc((size_t)np * sizeof(int));
    for (int p = 0; p < np; p++) all[p] = p;
    rc_attend_pages(kv, q, all, np, out);
    free(all);
}
