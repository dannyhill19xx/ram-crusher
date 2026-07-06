"""Parity test: the native C kernel (native/ramcrusher_kv.dll) must match the
validated Python reference (ramcrusher/kvpages.py) bit-for-bit (to float tol).
Skips cleanly if the DLL isn't built (no C compiler) so the suite stays green."""
import ctypes
import os
import numpy as np
import pytest

_DLL = os.path.join("native", "ramcrusher_kv.dll")
pytestmark = pytest.mark.skipif(not os.path.exists(_DLL),
                                reason="native kernel not built (run native/build.sh with a C compiler)")

F = ctypes.POINTER(ctypes.c_float)
I = ctypes.POINTER(ctypes.c_int)


def _lib():
    lib = ctypes.CDLL(os.path.abspath(_DLL))
    lib.rc_kv_create.restype = ctypes.c_void_p
    lib.rc_kv_create.argtypes = [F, F, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.rc_attend_topk.argtypes = [ctypes.c_void_p, F, ctypes.c_int, F]
    lib.rc_attend_full.argtypes = [ctypes.c_void_p, F, F]
    lib.rc_topk_pages.restype = ctypes.c_int
    lib.rc_topk_pages.argtypes = [ctypes.c_void_p, F, ctypes.c_int, I]
    lib.rc_kv_free.argtypes = [ctypes.c_void_p]
    return lib


def _p(a):
    return a.ctypes.data_as(F)


def test_native_kernel_matches_python_reference():
    from ramcrusher.kvpages import PagedKV
    rng = np.random.default_rng(0)
    n, d, page = 512, 16, 64
    K = np.ascontiguousarray((rng.standard_normal((n, d)) * 0.3).astype(np.float32))
    V = np.ascontiguousarray(rng.standard_normal((n, d)).astype(np.float32))
    q = np.ascontiguousarray(rng.standard_normal(d).astype(np.float32))
    K[300] = q * 3.0                          # the needle key
    V[300] = np.ones(d, np.float32) * 5.0

    lib = _lib()
    kv = lib.rc_kv_create(_p(K), _p(V), n, d, page)
    try:
        c_top = np.zeros(d, np.float32); lib.rc_attend_topk(kv, _p(q), 2, _p(c_top))
        c_full = np.zeros(d, np.float32); lib.rc_attend_full(kv, _p(q), _p(c_full))
        idx = (ctypes.c_int * 2)(); m = lib.rc_topk_pages(kv, _p(q), 2, idx)

        py = PagedKV(K, V, page)
        assert sorted(list(idx)[:m]) == py.topk_pages(q, 2)          # same pages selected
        assert np.allclose(c_top, py.attend(q, 2), atol=1e-2)        # same top-k attention
        assert np.allclose(c_full, py.attend_full(q), atol=1e-2)     # same full attention
    finally:
        lib.rc_kv_free(kv)
