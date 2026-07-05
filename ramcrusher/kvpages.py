"""[2]+[1] hot-path prototype: query-aware sparse attention over a PAGED KV cache
that can be offloaded — the Quest/InfLLM mechanism (FEASIBILITY §3, the v1 core).

The KV cache is split into fixed-size pages. Per decode step, instead of reading
the whole cache, we (a) estimate each page's *criticality* to the current query
from a cheap per-page key bound (Quest), (b) load only the top-k pages (which can
live on NVMe / peers — compose with tiered.prefetch_iter and net.DistributedStore),
and (c) attend over just those tokens. This keeps near-full-attention quality
while moving a fraction of the bytes — the whole thesis, applied to the KV hot path.

NOTE: this is a faithful numpy prototype of the mechanism (llama.cpp's internal
attention isn't reachable from Python). The native core would apply the same
selection at the CUDA/CPU-kernel level; same policy, same math.
"""
import numpy as np


class PagedKV:
    def __init__(self, K, V, page_size):
        self.K = np.asarray(K, dtype=float)
        self.V = np.asarray(V, dtype=float)
        self.p = page_size
        self.n = len(self.K)
        self.npages = (self.n + page_size - 1) // page_size
        # per-page key bounds — the cheap page summaries Quest scores against
        self.kmin = np.stack([self.K[i * page_size:(i + 1) * page_size].min(0) for i in range(self.npages)])
        self.kmax = np.stack([self.K[i * page_size:(i + 1) * page_size].max(0) for i in range(self.npages)])

    def criticality(self, q):
        """Per-page upper bound on max(q·k) within the page (Quest): for each dim
        take q[d]*kmax if q[d]>=0 else q[d]*kmin. High score => page likely holds a
        high-attention key, so it's worth loading."""
        q = np.asarray(q, dtype=float)
        qp = np.where(q >= 0, q, 0.0)
        qn = np.where(q < 0, q, 0.0)
        return self.kmax @ qp + self.kmin @ qn

    def topk_pages(self, q, k):
        est = self.criticality(q)
        return sorted(np.argsort(est)[::-1][:k].tolist())

    def tokens_touched(self, k):
        return sum(min((p + 1) * self.p, self.n) - p * self.p
                   for p in range(min(k, self.npages)))

    def _attend(self, q, idx):
        Kt, Vt = self.K[idx], self.V[idx]
        s = Kt @ np.asarray(q, dtype=float)
        s -= s.max()
        w = np.exp(s)
        w /= w.sum()
        return w @ Vt

    def attend_pages(self, q, pages):
        idx = np.concatenate([np.arange(p * self.p, min((p + 1) * self.p, self.n)) for p in pages])
        return self._attend(q, idx)

    def attend(self, q, k):
        """Attend over only the top-k query-critical pages."""
        return self.attend_pages(q, self.topk_pages(q, k))

    def attend_full(self, q):
        """Reference: attend over the entire KV cache."""
        return self._attend(q, np.arange(self.n))
