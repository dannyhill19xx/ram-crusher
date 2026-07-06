"""Tests for per-head gating (ramcrusher/head_gate.py): the outside-recent-mass
signal separates retrieval from local heads, and the online gate classifies."""
import numpy as np

from ramcrusher.head_gate import outside_recent_mass, OnlineHeadGate, _window_positions


def _unit_rows(rng, n, d):
    U = rng.standard_normal((n, d)).astype(np.float32)
    return U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)


def test_signal_separates_retrieval_from_local():
    rng = np.random.default_rng(0)
    n, d, page = 400, 16, 32
    # retrieval head: a distant position (100) has a distinct strong key and every
    # query points at it -> mass lands OUTSIDE the sink(0-31)+recent(last 64) window.
    u = _unit_rows(rng, 1, d)[0]
    Kr = (rng.standard_normal((n, d)) * 0.3).astype(np.float32)
    Kr[100] = (u * 5.0).astype(np.float32)
    Q_retr = np.tile((u * 5.0).astype(np.float32), (n, 1))
    # local head: each position a distinct strong direction; query = previous
    # position's key -> softmax peaks cleanly at t-1 (inside the recent window).
    Kl = (_unit_rows(rng, n, d) * 5.0).astype(np.float32)
    Q_local = np.concatenate([Kl[0:1], Kl[:-1]], axis=0)
    m_retr = outside_recent_mass(Q_retr, Kr, sink_pages=1, recent_pages=2, page=page, stride=20)
    m_local = outside_recent_mass(Q_local, Kl, sink_pages=1, recent_pages=2, page=page, stride=20)
    assert m_retr > 0.5          # distant needle -> most mass outside the window
    assert m_local < 0.15        # local -> almost all mass inside the recent window
    assert m_retr > m_local


def test_online_gate_reproduces_offline_signal():
    # the online accumulation (feed each step's outside-window softmax mass) must
    # equal the offline outside_recent_mass over the SAME positions — proving the
    # gate is estimable online at decode (during dense attention), not just on
    # constant synthetic inputs.
    rng = np.random.default_rng(3)
    n, d, page = 400, 16, 32
    K = (rng.standard_normal((n, d)) * 0.3).astype(np.float32)
    K[100] = np.ones(d, np.float32) * 3.0
    Q = np.tile((np.ones(d, np.float32) * 3.0), (n, 1)).astype(np.float32)
    stride = 20
    offline = outside_recent_mass(Q, K, 1, 2, page, stride=stride)
    g = OnlineHeadGate(threshold=0.05, warmup=1)
    for t in range(page * (1 + 2) + 1, n, stride):
        s = K[:t + 1] @ Q[t]; s -= s.max(); w = np.exp(s); w /= w.sum()
        win = _window_positions(t + 1, 1, 2, page)
        idx = np.concatenate([np.arange(p * page, min((p + 1) * page, t + 1)) for p in sorted(win)])
        g.update(1.0 - float(w[idx].sum()))
    assert abs(g.mean_outside - offline) < 1e-6


def test_online_gate_classifies_after_warmup():
    g = OnlineHeadGate(threshold=0.05, warmup=64)
    assert g.is_retrieval()                       # undecided during warmup -> safe default
    for _ in range(100):
        g.update(0.30)                            # lots of outside-window mass
    assert g.is_retrieval()
    g2 = OnlineHeadGate(threshold=0.05, warmup=64)
    for _ in range(100):
        g2.update(0.005)                          # almost all mass inside recent window
    assert not g2.is_retrieval()
    assert g2.mean_outside < 0.05
