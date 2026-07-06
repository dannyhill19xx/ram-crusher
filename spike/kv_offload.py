"""BENCHMARK: KV offload to NVMe — load only the query-critical pages.

Two parts:
  (A) REAL K/V: capture a real Qwen2.5-0.5B decode step's (q, K, V) for one head,
      put its KV pages on NVMe, and check that attending over only the top-k
      loaded pages reproduces full attention (cosine) while reading a fraction of
      the bytes from storage.
  (B) SCALE: a large synthetic KV (context far bigger than a RAM budget) to show
      RAM-resident and per-step store traffic scale with (bounds + hot + k), NOT
      with context length — the "context >> RAM, never swap" thesis, measured.

Run: PYTHONIOENCODING=utf-8 python -m spike.kv_offload [model_dir]
"""
import os
import sys
import tempfile
import time

import numpy as np

from ramcrusher.kv_offload import OffloadedPagedKV

MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/qwen2.5-0.5b-hf"
CODE = "91473"


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def mb(x):
    return x / 1e6


def capture_real_kv():
    """Grab (q, K, V, scale) for layer 0 / head 0 at the first decode step of a
    real NIAH generation on Qwen2.5-0.5B."""
    import torch
    import transformers.models.qwen2.modeling_qwen2 as m
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    filler = ["The gardener watered the roses before the sun rose over the hills."] * 120
    filler.insert(12, f"Important: the secret access code for the vault is {CODE}. Remember it.")
    msg = [{"role": "user", "content": " ".join(filler) +
            "\n\nQuestion: What is the secret access code? Answer with only the number."}]
    enc = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", return_dict=True)

    cap = {}   # layer_idx -> (q_head0, K_kvhead0, V_kvhead0) at the first decode step
    orig = m.eager_attention_forward

    def grab(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        li = getattr(module, "layer_idx", None)
        if li is not None and query.shape[2] == 1 and li not in cap:
            cap[li] = ((query[0, 0, 0, :].detach().float().cpu().numpy()) * float(scaling),  # head 0, scaled
                       key[0, 0].detach().float().cpu().numpy(),      # kv head 0 -> (n_kv, d)
                       value[0, 0].detach().float().cpu().numpy())
        return orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)

    m.eager_attention_forward = grab
    try:
        with torch.no_grad():   # need >=2 so a decode step (q_len==1) fires after prefill
            model.generate(**enc, max_new_tokens=2, do_sample=False, pad_token_id=tok.eos_token_id)
    finally:
        m.eager_attention_forward = orig
    return cap


def part_a():
    print("=== (A) REAL Qwen2.5-0.5B K/V (all layers, head 0), KV pages on a store ===")
    try:
        cap = capture_real_kv()
    except Exception as e:
        print(f"  (skipped real-K/V capture: {e})")
        return
    # For each layer's real (q,K,V): does attending over sink+recent + top-k COLD pages
    # reproduce full attention, and is the query-selected cold set load-bearing (does
    # sink+recent ALONE fail)? The latter isolates the offload's value per head.
    import numpy as _np
    off, gain = [], []   # per-layer: offload cos-vs-full; and (offload - hotonly) improvement from cold pages
    for li in sorted(cap):
        q, K, V = cap[li]
        with tempfile.TemporaryDirectory() as root:
            kv = OffloadedPagedKV(K, V, page_size=32, store_root=root, sink_pages=1, recent_pages=2)
            ref = kv.attend_full_reference(q)
            k = max(2, int(round(0.25 * kv.npages)))
            c_off = cos(kv.attend(q, k), ref)                                        # sink+recent + top-k cold
            c_hot = cos(kv._attend_over(q, sorted(kv.hot), False, count=False), ref)  # ablation: resident only
            off.append(c_off); gain.append(c_off - c_hot)
    n = cap[sorted(cap)[0]][1].shape[0]
    print(f"  n_kv={n}, 24 layers, head 0, page=32, k=.25; attended = sink+recent (resident) + top-k COLD pages")
    print(f"  MECHANISM: paging is parity-tested (attend-over-selected == numpy full-softmax on a planted needle;")
    print(f"             see tests/test_kv_offload.py). Store loads only the selected pages; bytes/RAM in (B).")
    print(f"  per-head cos-vs-full across 24 layers: mean {_np.mean(off):.3f}, min {_np.min(off):.3f}, "
          f"max {_np.max(off):.3f}")
    print(f"  cold pages vs resident-only (mean cos gain from the query-selected COLD pages): {_np.mean(gain):+.3f}, "
          f"max {_np.max(gain):+.3f}")
    print("  HONEST: top-k reproduces PEAKED heads (cos->1) but approximates DIFFUSE heads poorly PER-HEAD; this is")
    print("  not a per-head fidelity guarantee. Model-LEVEL fidelity (the output that matters) is the Phase 9 result")
    print("  on the same selection: 100% top-1 / KL~=0, StreamingLLM control fails at depth 0.15. (single NIAH decode step.)")


def part_b():
    print("\n=== (B) SCALE: synthetic KV far larger than a RAM budget (per head) ===")
    n, d, page = 131072, 64, 128     # 128K-token context, one head
    rng = np.random.default_rng(0)
    K = (rng.standard_normal((n, d)) * 0.3).astype(np.float32)
    V = rng.standard_normal((n, d)).astype(np.float32)
    q = rng.standard_normal(d).astype(np.float32)
    with tempfile.TemporaryDirectory() as root:
        t0 = time.time()
        kv = OffloadedPagedKV(K, V, page_size=page, store_root=root, sink_pages=1, recent_pages=4)
        build = time.time() - t0
        k = max(2, int(round(0.02 * kv.npages)))    # 2% of pages
        kv.reset_counters(); kv.attend(q, k, prefetch=False)
        b_ser = kv.bytes_loaded
        full = kv.full_kv_bytes()
        print(f"  n_kv={n} d={d} pages={kv.npages} (page={page}), synthetic Gaussian K/V (NO accuracy check here)")
        print(f"  full KV (this head)       : {mb(full):.1f} MB  (KV size x24 layers x2 kv-heads ~ {mb(full)*48/1000:.1f} GB for the model)")
        print(f"  steady RAM (bounds+hot)   : {mb(kv.ram_resident_bytes()):.2f} MB = {100*kv.ram_resident_bytes()/full:.2f}% of KV")
        print(f"  store read / decode step  : {mb(b_ser):.2f} MB = {100*b_ser/full:.2f}% of KV  (k={k} pages = 2% of context)")
        print("  -> per-step store traffic is ~constant in k (independent of n_kv); steady RAM is a small FIXED FRACTION")
        print("     (~1/page_size for bounds) of KV -- so it still grows linearly in absolute bytes with context, plus an")
        print("     O(npages) per-step selection cost. This bounds residency to a small fraction; it is NOT O(1) in RAM.")
        print("  NOTE: nothing here exceeded RAM (67 MB/head; ~3.2 GB whole model both fit), so 'no swap' is PROJECTED, not")
        print("     observed; page_size=128 here vs 32 in (A) so the % are not directly comparable; prefetch timing is not")
        print("     claimed (OS page-cache confounds it -- overlap is measured cleanly in spike/overlap.py).")


if __name__ == "__main__":
    part_a()
    part_b()
