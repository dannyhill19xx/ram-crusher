"""Generational, liveness-aware KV collector — a "GC for the context".

The user's idea: like a modern generational GC, in a long session drop the parts
of the context that have no more *live references*. LLM context has no HARD
reference graph, so "liveness" is estimated (H2O-style accumulated attention +
recency + explicit pins), and "collection" is REVERSIBLE (evict a cold page to a
disk tier; recall it if a later query selects it) rather than a hard free.

Design (honest about what is hard vs soft):
  - live signal : per-page accumulated attention (H2O) + recency + explicit pins.
  - HARD-protected (never evicted): the attention-SINK page(s), the recent/young
    window, and pinned pages.
  - SOFT-generational survival: every other resident page competes on liveness —
    the minor GC evicts the COLDEST (lowest liveness, then oldest) first, so
    heavy-hitters survive *by being evicted last*, NOT by a hard pin. (There is no
    separate "tenured space"; liveness ordering IS the generational behavior.)
  - tenured tier: evicted pages -> NVMe (ShardStore); per-page key bounds stay in
    RAM so any page can be re-scored (Quest) and RECALLED on demand.
  - minor GC : when resident pages exceed the RAM budget, evict coldest eligible
    to disk (NEVER swap — F3). Pre-eviction makes room before append/recall so
    resident count never exceeds the budget.
  - major GC : (optional, LOSSY) summarize a cold run into one page.

Honest limits: (1) liveness is an ESTIMATE, not proven reachability — eviction is
reversible and the only failure mode is a quality dip (a needed-but-mis-ranked
page stays on disk), never a crash. (2) "budget" is a LOGICAL resident-page cap,
not a measured RSS bound (per-page bounds for all pages stay in RAM and grow with
context). (3) requires budget >= sink+young.
"""
import numpy as np

from ramcrusher.tiered import ShardStore

_F32 = np.float32


class GenerationalKVCollector:
    def __init__(self, d, page_size, ram_budget_pages, store_root,
                 young_pages=2, sink_pages=1):
        self.d = d
        self.p = page_size
        self.young_pages = young_pages
        self.sink_pages = sink_pages
        self.budget = int(ram_budget_pages)
        # budget must fit the hard-protected set, else the cap can't be honoured
        assert self.budget >= sink_pages + young_pages, \
            f"ram_budget_pages ({self.budget}) must be >= sink_pages+young_pages ({sink_pages+young_pages})"
        self.store = ShardStore(store_root)

        self.npages = 0
        self.n = 0
        self.kmin, self.kmax = [], []
        self.liveness, self.last_used, self.created = [], [], []
        self.pinned = set()
        self._res = {}                                  # page -> (K, V) when resident
        self._on_disk = set()
        self.step = 0
        self.stats = dict(evictions=0, recalls=0, appended=0, collections=0, peak_resident=0)

    # ---------- growth ----------
    def append_page(self, Kp, Vp):
        Kp = np.ascontiguousarray(Kp, _F32); Vp = np.ascontiguousarray(Vp, _F32)
        self._enforce_budget(self.budget - 1)            # make room BEFORE adding
        pg = self.npages
        self.kmin.append(Kp.min(0)); self.kmax.append(Kp.max(0))
        self.liveness.append(0.0); self.last_used.append(self.step); self.created.append(self.step)
        self._res[pg] = (Kp, Vp)
        self.npages += 1
        self.n += len(Kp)
        self.stats["appended"] += 1
        self.stats["peak_resident"] = max(self.stats["peak_resident"], len(self._res))
        assert len(self._res) <= self.budget             # invariant: fail loud, don't overshoot silently

    def append_tokens(self, K, V):
        K = np.ascontiguousarray(K, _F32); V = np.ascontiguousarray(V, _F32)
        for a in range(0, len(K), self.p):
            self.append_page(K[a:a + self.p], V[a:a + self.p])

    # ---------- residency ----------
    def _evict(self, pg):
        Kp, Vp = self._res.pop(pg)
        self.store.put(f"g{pg}", Kp.tobytes() + Vp.tobytes())
        self._on_disk.add(pg)
        self.stats["evictions"] += 1

    def _recall(self, pg):
        blob = self.store.get(f"g{pg}")
        rows = len(blob) // (self.d * 4 * 2)
        half = rows * self.d * 4
        Kp = np.frombuffer(blob[:half], _F32).reshape(rows, self.d).copy()
        Vp = np.frombuffer(blob[half:], _F32).reshape(rows, self.d).copy()
        self._res[pg] = (Kp, Vp)
        self._on_disk.discard(pg)
        self.stats["recalls"] += 1

    def _protected(self, pg):
        """HARD-protected: attention-sink, recent/young window, pinned. (Heavy-hitters
        are NOT hard-protected — they survive softly via the liveness eviction order.)"""
        return (pg in self.pinned) or (pg < self.sink_pages) or (pg >= self.npages - self.young_pages)

    def _enforce_budget(self, target=None, keep=None):
        cap = self.budget if target is None else max(0, target)
        if len(self._res) <= cap:
            return
        self.stats["collections"] += 1
        keep = keep or set()
        elig = [pg for pg in self._res if not self._protected(pg) and pg not in keep]
        elig.sort(key=lambda p: (self.liveness[p], self.last_used[p]))   # coldest first
        i = 0
        while len(self._res) > cap and i < len(elig):
            self._evict(elig[i]); i += 1

    # ---------- the live signal: observe a query ----------
    def observe(self, query, k, scale=1.0, pin=None):
        if self.npages == 0:
            raise RuntimeError("observe() before any append_page/append_tokens")
        # WASTE working-set rule (backlog #11, spike/gc_working_set_sweep.py 2026-08-01):
        # a step needs (sink + young + k) pages resident simultaneously. Below that the
        # post-recall invariant `len(_res) <= budget` fires with a cryptic message; above
        # it, hit rate rises smoothly with headroom. Fail loud with the diagnosis instead.
        ws = self.sink_pages + self.young_pages + max(1, int(k))
        if self.budget < ws:
            raise ValueError(
                f"ram_budget_pages ({self.budget}) < working set "
                f"(sink+young+k = {self.sink_pages}+{self.young_pages}+{k} = {ws}); "
                f"the collector cannot hold one step's residents at once. "
                f"Raise the budget, lower k, or reduce sink/young."
            )
        self.step += 1
        q = np.ascontiguousarray(query, _F32).reshape(-1) * _F32(scale)
        if pin is not None:
            self.pinned.add(int(pin))
        # criticality (Quest upper bound) over ALL pages from RAM-resident bounds
        kmin = np.stack(self.kmin); kmax = np.stack(self.kmax)
        qp = np.where(q >= 0, q, _F32(0.0)); qn = np.where(q < 0, q, _F32(0.0))
        est = kmax @ qp + kmin @ qn
        kk = max(1, min(self.npages, k))
        sel = set(np.argsort(est)[::-1][:kk].tolist())
        sel |= set(range(min(self.sink_pages, self.npages)))                 # sink (forced)
        sel |= set(range(max(0, self.npages - self.young_pages), self.npages))  # recent (forced)
        sel = sorted(sel)
        # reversible collection: pre-evict to make room for the recalls, keeping the
        # selected set, so resident never exceeds the budget even transiently.
        recall = [pg for pg in sel if pg in self._on_disk]
        self._enforce_budget(self.budget - len(recall), keep=set(sel))
        for pg in recall:
            self._recall(pg)
        self.stats["peak_resident"] = max(self.stats["peak_resident"], len(self._res))
        assert len(self._res) <= self.budget
        # attend over selected pages; accrue per-page attention as the liveness signal
        Ks, Vs, spans = [], [], []
        for pg in sel:
            Kp, Vp = self._res[pg]
            Ks.append(Kp); Vs.append(Vp); spans.append((pg, len(Kp)))
        Kt = np.concatenate(Ks); Vt = np.concatenate(Vs)
        s = Kt @ q; s -= s.max()
        w = np.exp(s); w /= w.sum()
        out = w @ Vt
        off = 0
        for pg, ln in spans:
            self.liveness[pg] += float(w[off:off + ln].sum()); off += ln
            self.last_used[pg] = self.step
        self._enforce_budget()
        return out

    # ---------- optional lossy major GC (compaction) ----------
    def major_gc_summarize(self, pages):
        """LOSSY compaction: mean-pool a run of pages into one summary vector pair.
        Demonstrative; a different (lossy) contract from lossless eviction."""
        Ks, Vs = [], []
        for pg in pages:
            if pg not in self._res:
                self._recall(pg)
            Kp, Vp = self._res[pg]
            Ks.append(Kp.mean(0)); Vs.append(Vp.mean(0))
        self._enforce_budget()
        return np.stack(Ks).mean(0), np.stack(Vs).mean(0)

    # ---------- accounting ----------
    def resident_pages(self):
        return len(self._res)

    def liveness_rate(self):
        """Per-page attention RATE = cumulative liveness / steps the page has existed.
        Removes the causal-availability bias (early pages accrue more just by being
        present longer). Sink/young pages are force-selected every step, so exclude
        them when judging *emergent* concentration."""
        rate = np.zeros(self.npages, _F32)
        for pg in range(self.npages):
            avail = max(1, self.step - self.created[pg])
            rate[pg] = self.liveness[pg] / avail
        return rate

    def finalize_stats(self):
        # a page "died" if it is cold (on disk) at session end
        self.stats["died_at_end"] = len(self._on_disk)
        self.stats["resident_at_end"] = len(self._res)
        return self.stats
