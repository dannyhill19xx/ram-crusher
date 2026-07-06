"""The RAM Crusher systems win: KV cache offloaded to NVMe, load only the
query-critical pages.

The in-graph op (native/llamacpp-sparse-kv.patch) proved query-aware selection
preserves a real model's output. This module turns that *accuracy* result into the
*systems* result the whole project is about: hold a KV cache far larger than RAM
without swapping.

Mechanism (Quest/InfLLM + LMCache-style tiering):
- Cold KV pages live as blobs on NVMe (ShardStore).
- Per-page key min/max BOUNDS live in RAM (tiny: npages x 2 x d), plus the
  attention-sink page(s) and a recent window are kept resident (hot).
- Per decode step: score pages from the RAM-resident bounds (Quest criticality),
  pick the top-k, LOAD ONLY those pages from NVMe (optionally prefetched to hide
  the read), and attend over them.

Result: **per-step bytes read from storage scale with k, not n_kv**; and
steady-state RAM residency is a small FRACTION (~1/page_size for the bounds, plus
the hot pages) of the full KV.

Honest scope (do not overstate):
- Residency is a *fixed fraction*, not constant in absolute bytes: the per-page
  bounds are 1/page_size of the KV and still grow linearly with context (e.g.
  ~3.9 GB of bounds alone at a 500 GB KV). The per-step selection is O(npages*d)
  CPU that likewise grows with context. So this bounds RAM to a small fraction and
  makes per-step store traffic ~constant in k — it does not make RAM O(1).
- `ram_resident_bytes()` is STEADY-STATE (bounds + hot). It excludes the transient
  per-step working set (the k selected pages are materialized + concatenated
  during `attend`, peak ≈ bounds+hot+~2*k*page_bytes) and the BUILD-TIME peak (this
  prototype computes bounds by scanning the full K/V held in RAM — the O(1)/token
  incremental maintenance a real decoder needs is design intent, NOT implemented
  here).
- On a box where the whole KV fits in RAM, streaming from a store is slower than
  keeping it resident; the point is *enabling* a >RAM context without swap. No run
  here actually exceeded RAM, so swap-avoidance is projected, not observed.
- This is the offload MECHANISM at the KV-attention layer (bytes/RAM accounting +
  correctness on real K/V). It is NOT wired into llama.cpp's decode loop, and no
  end-to-end/latency win is claimed. `ShardStore` writes a temp dir (any disk) and
  the OS page cache may serve reads from RAM, so `bytes_loaded` is an accounting
  proxy, not proof of physical NVMe I/O.
"""
import numpy as np

from ramcrusher.tiered import ShardStore, prefetch_iter

_F32 = np.float32


class OffloadedPagedKV:
    def __init__(self, K, V, page_size, store_root, sink_pages=1, recent_pages=2):
        K = np.ascontiguousarray(K, dtype=_F32)
        V = np.ascontiguousarray(V, dtype=_F32)
        self.n, self.d = K.shape
        self.p = page_size
        self.npages = (self.n + page_size - 1) // page_size
        self.store = ShardStore(store_root)

        # per-page key bounds — the only per-page thing that MUST stay in RAM.
        # (Computed here by scanning the full in-RAM K/V; a real decoder would
        # maintain these incrementally O(d)/token — that is design intent, not done here.)
        self.kmin = np.empty((self.npages, self.d), _F32)
        self.kmax = np.empty((self.npages, self.d), _F32)
        for pg in range(self.npages):
            a, b = pg * page_size, min((pg + 1) * page_size, self.n)
            Kp, Vp = K[a:b], V[a:b]
            self.kmin[pg] = Kp.min(0)
            self.kmax[pg] = Kp.max(0)
            blob = Kp.tobytes() + Vp.tobytes()            # page K||V on the store
            self.store.put(f"p{pg}", blob)

        # sink + recent pages stay resident (StreamingLLM local window + sinks)
        hot = set(range(min(sink_pages, self.npages)))
        hot |= set(range(max(0, self.npages - recent_pages), self.npages))
        self.hot = hot
        self._hot = {pg: self._read_page_arrays(pg, count=False) for pg in hot}

        self.bytes_loaded = 0        # bytes read FROM STORE (excludes resident hot)
        self.loads = 0

    # ---- storage ----
    def _read_page_arrays(self, pg, count=True):
        a, b = pg * self.p, min((pg + 1) * self.p, self.n)
        rows = b - a
        blob = self.store.get(f"p{pg}")
        if count:
            self.bytes_loaded += len(blob)
            self.loads += 1
        half = rows * self.d * 4
        Kp = np.frombuffer(blob[:half], _F32).reshape(rows, self.d)
        Vp = np.frombuffer(blob[half:], _F32).reshape(rows, self.d)
        return Kp, Vp

    def _get_page(self, pg):
        if pg in self._hot:
            return self._hot[pg]          # RAM-resident, no store read
        return self._read_page_arrays(pg)  # NVMe read (counted)

    # ---- selection (from RAM-resident bounds only) ----
    def criticality(self, q):
        q = np.asarray(q, dtype=_F32)
        qp = np.where(q >= 0, q, _F32(0.0))
        qn = np.where(q < 0, q, _F32(0.0))
        return self.kmax @ qp + self.kmin @ qn

    def select(self, q, k):
        est = self.criticality(q)
        top = np.argsort(est)[::-1][:k].tolist()
        return sorted(set(top) | self.hot)

    # ---- attention over only the selected pages ----
    def _attend_over(self, q, pages, prefetch, count=True):
        q = np.asarray(q, dtype=_F32)
        cold = [pg for pg in pages if pg not in self._hot]
        loaded = {}
        if prefetch and cold:                              # overlap NVMe reads with compute
            for pg, arr in prefetch_iter(cold, lambda p: self._read_page_arrays(p, count=False)):
                loaded[pg] = arr
                if count:
                    a, b = pg * self.p, min((pg + 1) * self.p, self.n)
                    self.bytes_loaded += (b - a) * self.d * 4 * 2
                    self.loads += 1
        Ks, Vs = [], []
        for pg in pages:
            if pg in self._hot:
                Kp, Vp = self._hot[pg]                     # RAM-resident
            elif pg in loaded:
                Kp, Vp = loaded[pg]                        # already prefetched (counted above)
            else:
                Kp, Vp = self._read_page_arrays(pg, count=count)   # NVMe read
            Ks.append(Kp); Vs.append(Vp)
        Kt = np.concatenate(Ks); Vt = np.concatenate(Vs)
        s = Kt @ q
        s -= s.max()
        w = np.exp(s); w /= w.sum()
        return w @ Vt

    def reset_counters(self):
        self.bytes_loaded = 0
        self.loads = 0

    def attend(self, q, k, prefetch=False):
        return self._attend_over(q, self.select(q, k), prefetch)

    def attend_full_reference(self, q):
        """Attend over ALL pages — the correctness reference (not counted as traffic)."""
        return self._attend_over(q, list(range(self.npages)), prefetch=False, count=False)

    # ---- accounting ----
    def ram_resident_bytes(self):
        """STEADY-STATE residency = per-page bounds + hot (sink/recent) pages.
        Excludes the transient per-step working set (see class docstring)."""
        bounds = self.kmin.nbytes + self.kmax.nbytes
        hot = sum(Kp.nbytes + Vp.nbytes for Kp, Vp in self._hot.values())
        return bounds + hot

    def full_kv_bytes(self):
        return self.n * self.d * 4 * 2
