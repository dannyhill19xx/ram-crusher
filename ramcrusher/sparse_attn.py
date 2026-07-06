"""Query-aware sparse-KV attention on a REAL transformer, driven by the native
kernel — the honest, verifiable substitute for the in-graph llama.cpp port.

The kvpages mechanism (Quest/InfLLM: per-page key min/max bounds -> top-k page
selection -> attend over only those pages) was validated on *synthetic* Q/K/V
(cos 1.000, 1/32 of tokens). This module applies the SAME mechanism inside a
real pretrained model's attention (HF transformers, `eager` path) so we can test
the hypothesis on real, learned attention with real weights.

SCOPE — QUALITY ONLY, NO SYSTEMS CLAIM. This prototype rebuilds the paged KV
every decode step (`rc_kv_create` copies K/V and scans all keys for the per-page
min/max bounds), so it touches ~100% of the cache and is SLOWER than dense. It
measures whether the SELECTION policy preserves a real model's output; it saves
no RAM, bandwidth, or latency. The reported "KV read %" is the fraction an
in-graph kernel COULD skip, not bytes this code skips.

Why here and not llama.cpp: modifying ggml's attention graph is deferred effort,
not a hard block — it needs cmake (pip-installable) + a C++ toolchain not set up
here (zig can compile C++). The exact ggml hook points (`build_attn_mha`,
`ggml_soft_max_ext`, `set_input_kq_mask_impl`) are known; landing it is a
transcription of the method whose QUALITY is validated here.

Interception (transformers 5.13, Qwen2): we reassign the module-global
`eager_attention_forward`. At a DECODE step (q_len==1) on a target layer we get
per-head query (post-RoPE), the full cached K/V (post-RoPE, PRE-repeat_kv, 2 GQA
heads), and `scaling`=1/sqrt(head_dim). We route each query head's attention over
its GQA KV head through the selected backend and return the exact output shape HF
expects: (B, q_len, num_heads, head_dim). Prefill (q_len>1) stays dense.

Scaling: PagedKV/native attend over raw q·k then softmax (no 1/sqrt(d)). We
pre-scale q by `scaling`; since scaling>0 the top-k argsort is unchanged and the
softmax matches HF exactly.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field

import numpy as np

_DLL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "native", "ramcrusher_kv.dll")
_F = ctypes.POINTER(ctypes.c_float)
_I = ctypes.POINTER(ctypes.c_int)


def _p(a: np.ndarray):
    return a.ctypes.data_as(_F)


class NativeKV:
    """Thin ctypes wrapper over one paged-KV handle in native/ramcrusher_kv.dll.

    Build once per (layer, kv-head) per decode step from the cached K/V of that
    head, then query with each Q-head that maps to it. The kernel COPIES K/V and
    precomputes per-page bounds, so the numpy inputs may be freed after create().
    """

    _lib = None

    @classmethod
    def _load(cls):
        if cls._lib is None:
            lib = ctypes.CDLL(os.path.abspath(_DLL))
            lib.rc_kv_create.restype = ctypes.c_void_p
            lib.rc_kv_create.argtypes = [_F, _F, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.rc_kv_npages.restype = ctypes.c_int
            lib.rc_kv_npages.argtypes = [ctypes.c_void_p]
            lib.rc_topk_pages.restype = ctypes.c_int
            lib.rc_topk_pages.argtypes = [ctypes.c_void_p, _F, ctypes.c_int, _I]
            lib.rc_attend_pages.argtypes = [ctypes.c_void_p, _F, _I, ctypes.c_int, _F]
            lib.rc_attend_topk.argtypes = [ctypes.c_void_p, _F, ctypes.c_int, _F]
            lib.rc_attend_full.argtypes = [ctypes.c_void_p, _F, _F]
            lib.rc_kv_free.argtypes = [ctypes.c_void_p]
            cls._lib = lib
        return cls._lib

    @staticmethod
    def available() -> bool:
        return os.path.exists(_DLL)

    def __init__(self, K: np.ndarray, V: np.ndarray, page_size: int):
        lib = self._load()
        self.K = np.ascontiguousarray(K, dtype=np.float32)
        self.V = np.ascontiguousarray(V, dtype=np.float32)
        self.n, self.d = self.K.shape
        self.page_size = page_size
        self.handle = lib.rc_kv_create(_p(self.K), _p(self.V), self.n, self.d, page_size)
        self.npages = lib.rc_kv_npages(self.handle)

    def topk_pages(self, q: np.ndarray, k: int) -> list[int]:
        lib = self._load()
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        buf = (ctypes.c_int * k)()
        m = lib.rc_topk_pages(self.handle, _p(q), k, buf)
        return sorted(list(buf)[:m])

    def attend_pages(self, q: np.ndarray, pages: list[int]) -> np.ndarray:
        lib = self._load()
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        idx = (ctypes.c_int * len(pages))(*pages)
        out = np.zeros(self.d, dtype=np.float32)
        lib.rc_attend_pages(self.handle, _p(q), ctypes.cast(idx, _I), len(pages), _p(out))
        return out

    def attend_topk(self, q: np.ndarray, k: int) -> np.ndarray:
        lib = self._load()
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        out = np.zeros(self.d, dtype=np.float32)
        lib.rc_attend_topk(self.handle, _p(q), k, _p(out))
        return out

    def attend_full(self, q: np.ndarray) -> np.ndarray:
        lib = self._load()
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        out = np.zeros(self.d, dtype=np.float32)
        lib.rc_attend_full(self.handle, _p(q), _p(out))
        return out

    def free(self):
        if self.handle:
            self._load().rc_kv_free(self.handle)
            self.handle = None


@dataclass
class SparseConfig:
    """How to select KV pages at decode.

    mode:  'dense'  -> no sparsity (baseline passthrough; must equal unpatched)
           'topk'   -> query-aware top-k pages (Quest criticality) — OUR method
           'recent' -> keep only the last k pages (StreamingLLM-ish control)
           'random' -> k random pages (control: shows selection must be smart)
    include_sink:  always keep page 0 (attention-sink tokens)
    recent_pages:  always keep the last N pages (local window)
    backend: 'native' (the C kernel) or 'python' (PagedKV reference)
    layers:  None => all layers, else a set of layer indices to sparsify
    """
    page_size: int = 32
    k_frac: float = 0.25          # fraction of pages to keep as top-k
    k_min: int = 4
    mode: str = "topk"
    include_sink: bool = False
    recent_pages: int = 0
    backend: str = "native"
    layers: set | None = None

    def k_for(self, n_pages: int) -> int:
        return max(self.k_min, int(round(self.k_frac * n_pages)))


@dataclass
class Stats:
    decode_steps: int = 0
    head_calls: int = 0
    tokens_touched: int = 0
    tokens_total: int = 0
    kernel_used: bool = False
    _steps_seen: set = field(default_factory=set)

    @property
    def frac_tokens(self) -> float:
        return self.tokens_touched / self.tokens_total if self.tokens_total else 0.0


class _Handle:
    def __init__(self, cfg, orig, stats):
        self.cfg = cfg
        self._orig = orig
        self.stats = stats

    def uninstall(self):
        import transformers.models.qwen2.modeling_qwen2 as m
        m.eager_attention_forward = self._orig


def _select_pages(kv, q_scaled, cfg, n_pages, use_python, py):
    """Return the page-index list to attend over, per the config's mode."""
    k = cfg.k_for(n_pages)
    if cfg.mode == "topk":
        pages = (py.topk_pages(q_scaled, k) if use_python else kv.topk_pages(q_scaled, k))
    elif cfg.mode == "recent":
        pages = list(range(max(0, n_pages - k), n_pages))
    elif cfg.mode == "random":
        rng = np.random.default_rng(0)
        pages = sorted(rng.choice(n_pages, size=min(k, n_pages), replace=False).tolist())
    else:
        raise ValueError(cfg.mode)
    if cfg.include_sink and 0 not in pages:
        pages = [0] + pages
    for r in range(1, cfg.recent_pages + 1):
        if n_pages - r >= 0 and (n_pages - r) not in pages:
            pages.append(n_pages - r)
    return sorted(set(pages))


def install(cfg: SparseConfig) -> _Handle:
    """Monkeypatch transformers' Qwen2 eager attention to apply sparse-KV
    selection at decode. Returns a handle carrying live stats + uninstall()."""
    import transformers.models.qwen2.modeling_qwen2 as m
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    orig = m.eager_attention_forward
    stats = Stats()
    use_python = (cfg.backend == "python")

    def sparse_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        import torch
        q_len = query.shape[2]
        target = cfg.layers is None or getattr(module, "layer_idx", None) in cfg.layers
        # Only sparsify a single-token decode step on a target layer.
        if cfg.mode == "dense" or q_len != 1 or not target:
            return orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)

        B, Hq, _, d = query.shape
        Hkv = key.shape[1]
        kv_len = key.shape[2]
        groups = module.num_key_value_groups
        n_pages = (kv_len + cfg.page_size - 1) // cfg.page_size
        k = cfg.k_for(n_pages)
        if n_pages <= k:  # nothing to gain from sparsity yet -> dense
            return orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)

        key_np = key[0].detach().to(torch.float32).cpu().numpy()      # (Hkv, kv_len, d)
        val_np = value[0].detach().to(torch.float32).cpu().numpy()
        q_np = (query[0, :, 0, :].detach().to(torch.float32).cpu().numpy()) * float(scaling)

        out = np.empty((Hq, d), dtype=np.float32)
        from ramcrusher.kvpages import PagedKV
        for kvh in range(Hkv):
            K = np.ascontiguousarray(key_np[kvh])
            V = np.ascontiguousarray(val_np[kvh])
            kv = None if use_python else NativeKV(K, V, cfg.page_size)
            py = PagedKV(K, V, cfg.page_size) if use_python else None
            if not use_python:
                stats.kernel_used = True
            try:
                for h in range(kvh * groups, (kvh + 1) * groups):
                    qh = q_np[h]
                    pages = _select_pages(kv, qh, cfg, n_pages, use_python, py)
                    if use_python:
                        o = py.attend_pages(qh, pages)
                    else:
                        o = kv.attend_pages(qh, pages)
                    out[h] = o
                    stats.head_calls += 1
                    stats.tokens_touched += sum(
                        min((pp + 1) * cfg.page_size, kv_len) - pp * cfg.page_size for pp in pages)
                    stats.tokens_total += kv_len
            finally:
                if kv is not None:
                    kv.free()

        key_layer = (getattr(module, "layer_idx", 0), kv_len)
        stats._steps_seen.add(key_layer)
        stats.decode_steps = len(stats._steps_seen)
        t = torch.from_numpy(out).to(query.dtype).reshape(1, 1, Hq, d)  # (B, q_len, H, d)
        return t, None

    m.eager_attention_forward = sparse_eager
    return _Handle(cfg, orig, stats)
