"""Per-head gating for the generational KV collector.

Phase 11 measured that query-aware collection HELPS retrieval heads but only adds
churn (and can hurt) on local/recency heads. So the collector should be applied
SELECTIVELY per head. This module provides the cheap online signal that predicts
which is which, and the gated policy.

The signal — `outside_recent_mass`: the fraction of a head's attention mass that
lands OUTSIDE the always-resident sink+recent window. A local/recency head puts
~all its mass on the recent window (outside_mass ~ 0) -> recent-only suffices, so
collect aggressively (keep only sink+recent, no query-aware recall). A retrieval
head puts real mass on distant pages (outside_mass > 0) -> use the query-aware
collector so those distant pages are recalled on demand.

This is estimable online at decode with negligible cost: at each step accumulate
the softmax weight that falls outside the sink+recent window (the model already
computed the weights). No extra model passes.
"""
import numpy as np

_F32 = np.float32


def _window_positions(upto, sink_pages, recent_pages, page):
    npg = (upto + page - 1) // page
    pages = set(range(min(sink_pages, npg))) | set(range(max(0, npg - recent_pages), npg))
    return pages


def outside_recent_mass(Q, K, sink_pages=1, recent_pages=2, page=32, stride=50):
    """Mean fraction of full-attention mass that falls OUTSIDE the sink+recent
    window, over causal positions sampled every `stride`. The head-gating signal.
    (Offline estimator over captured Q/K; the online form accumulates the same
    weight during decode.)"""
    K = np.asarray(K, _F32); Q = np.asarray(Q, _F32)
    n = len(K)
    masses = []
    for t in range(page * (sink_pages + recent_pages) + 1, n, stride):
        q = Q[t]
        s = K[:t + 1] @ q; s -= s.max(); w = np.exp(s); w /= w.sum()
        win = _window_positions(t + 1, sink_pages, recent_pages, page)
        idx = np.concatenate([np.arange(p * page, min((p + 1) * page, t + 1)) for p in sorted(win)])
        inside = float(w[idx].sum())
        masses.append(1.0 - inside)
    return float(np.mean(masses)) if masses else 0.0


class OnlineHeadGate:
    """Accumulates outside-recent attention mass online (one scalar per head) and
    classifies the head as 'retrieval' (use the collector) or 'local' (recent-only)
    once enough evidence is seen."""

    def __init__(self, threshold=0.05, warmup=64):
        self.threshold = threshold
        self.warmup = warmup
        self.outside = 0.0
        self.steps = 0

    def update(self, weight_outside_window):
        """weight_outside_window = softmax mass this step that fell outside sink+recent."""
        self.outside += float(weight_outside_window)
        self.steps += 1

    @property
    def mean_outside(self):
        return self.outside / self.steps if self.steps else 0.0

    def is_retrieval(self):
        """Undecided during warmup (default to the safe query-aware collector)."""
        if self.steps < self.warmup:
            return True
        return self.mean_outside >= self.threshold
