"""EXPERIMENT: does the native kvpages kernel preserve a REAL model's answer while
reading a fraction of the KV cache?

We run Qwen2.5-0.5B (real weights, HF transformers, CPU) on a needle-in-a-haystack
task and, at every decode step, replace full attention with query-aware top-k
KV-page selection computed by the native C kernel (native/ramcrusher_kv.dll) via
ramcrusher.sparse_attn. We compare, on the identical prompt:

  dense   full attention (baseline; the answer we must preserve)
  topk    native Quest top-k pages          <- OUR method
  recent  last-k pages (StreamingLLM-ish)   <- control
  random  k random pages                    <- control (selection must be smart)

Metrics per run: needle recalled (free greedy generation)? and, teacher-forced on
the dense model's own tokens, the SPARSE decode logits' top-1/argmax agreement +
KL divergence + cosine vs dense. KVread% is the SELECTION fraction (what an in-graph
kernel could skip) — NOT bytes saved: this prototype re-materializes the whole KV
cache each step (rc_kv_create scans all keys), so it measures selection QUALITY on
real learned attention, not RAM/latency. This upgrades the kvpages claim from
synthetic Q/K/V to a real model's learned attention (quality only).

Run:  PYTHONIOENCODING=utf-8 python -m spike.real_model_sparse_kv [model_dir]
"""
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ramcrusher.sparse_attn import NativeKV, SparseConfig, install
from ramcrusher.kvpages import PagedKV

MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/qwen2.5-0.5b-hf"
CODE = "91473"                 # the needle value the model must retrieve
DISTRACTOR = "20386"           # a decoy number elsewhere; recall must disambiguate
PAGE_SIZE = 32
MAX_NEW = 24


def build_prompt(tok, depth: float, n_filler: int = 130):
    """Neutral haystack with the needle inserted at a given depth fraction."""
    filler = [
        "The gardener checked the soil moisture before watering the roses each morning.",
        "A gentle breeze carried the scent of pine across the quiet valley.",
        "The library reopened after the long renovation of its eastern wing.",
        "Migrating cranes paused at the wetland to rest during their journey south.",
        "The bakery on the corner sold out of sourdough well before noon.",
        "Rain tapped softly on the tin roof throughout the calm autumn evening.",
        "The old clock tower still chimed on the hour despite its worn gears.",
        "Volunteers repainted the fence along the coastal walking path last spring.",
        "The chef simmered the broth slowly to draw out its deep flavor.",
        "Children flew bright kites over the hill while the afternoon light faded.",
    ]
    haystack = [filler[i % len(filler)] for i in range(n_filler)]
    # A DISTRACTOR number elsewhere: recall must disambiguate, not just copy any
    # digit-run. The question asks for the VAULT code (CODE), not the archive code.
    haystack.insert(max(1, int((1 - depth) * len(haystack))),
                    f"For reference, the old archive code was {DISTRACTOR}.")
    needle = f"Important: the secret access code for the vault is {CODE}. Remember it."
    pos = max(1, min(len(haystack) - 1, int(depth * len(haystack))))
    haystack.insert(pos, needle)
    context = " ".join(haystack)
    msg = [{"role": "user",
            "content": context + "\n\nQuestion: What is the secret access code for the vault? "
                                  "Answer with only the number."}]
    enc = tok.apply_chat_template(msg, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    return enc, pos, len(haystack)


def run(model, tok, enc, cfg=None):
    """Free generation (the real end-to-end test): the model picks its own tokens,
    so every decode step after the first goes through the sparse path."""
    handle = install(cfg) if cfg is not None else None
    try:
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                  return_dict_in_generate=True,
                                  pad_token_id=tok.eos_token_id)
        gen_ids = out.sequences[0][enc["input_ids"].shape[1]:]
        text = tok.decode(gen_ids, skip_special_tokens=True)
        stats = handle.stats if handle else None
        return text.strip(), gen_ids, stats
    finally:
        if handle:
            handle.uninstall()


def tf_logits(model, enc, forced_ids, cfg=None):
    """Teacher-forced decode: feed identical tokens one-at-a-time (q_len==1, so
    the SPARSE path fires) and collect per-step logits. Same inputs across configs
    => an honest fidelity measurement of the sparsified decode vs dense."""
    handle = install(cfg) if cfg is not None else None
    try:
        with torch.no_grad():
            out = model(input_ids=enc["input_ids"], use_cache=True)
            past = out.past_key_values
            rows = []
            for tid in forced_ids:
                step = model(input_ids=torch.tensor([[int(tid)]]),
                             past_key_values=past, use_cache=True)
                past = step.past_key_values
                rows.append(step.logits[0, -1].detach().to(torch.float32).cpu().numpy())
        return np.array(rows)
    finally:
        if handle:
            handle.uninstall()


def parity_check():
    """Prove the native kernel == the validated PagedKV reference on real-shaped
    tensors, through the exact APIs the experiment uses."""
    rng = np.random.default_rng(1)
    K = (rng.standard_normal((300, 64)) * 0.3).astype(np.float32)
    V = rng.standard_normal((300, 64)).astype(np.float32)
    q = rng.standard_normal(64).astype(np.float32)
    kv = NativeKV(K, V, PAGE_SIZE)
    py = PagedKV(K, V, PAGE_SIZE)
    k = 4
    same_pages = kv.topk_pages(q, k) == py.topk_pages(q, k)
    pages = py.topk_pages(q, k)
    close = np.allclose(kv.attend_pages(q, pages), py.attend_pages(q, pages), atol=1e-2)
    full_close = np.allclose(kv.attend_full(q), py.attend_full(q), atol=1e-2)
    kv.free()
    return same_pages and close and full_close


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def compare(tl, ref):
    """Fidelity of sparse decode logits vs dense, per teacher-forced step.
    Returns (top-1 argmax agreement, mean KL(dense||sparse), mean cos, min cos).
    top-1 and KL are the honest measures; cosine over a 151k vocab is lenient."""
    agree, kls, coss = [], [], []
    for i in range(len(ref)):
        agree.append(np.argmax(tl[i]) == np.argmax(ref[i]))
        p, q = _softmax(ref[i]), _softmax(tl[i])
        kls.append(float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12)))))
        coss.append(cos(tl[i], ref[i]))
    return float(np.mean(agree)), float(np.mean(kls)), float(np.mean(coss)), float(np.min(coss))


def main():
    t0 = time.time()
    print(f"native kernel available: {NativeKV.available()}")
    print(f"native==python parity on real-shaped tensors: {parity_check()}")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32,
                                                 attn_implementation="eager").eval()

    # (label, config). "topk" = pure Quest (no sink/recent); "topk+sink+rec2" =
    # the standard robust recipe (Quest/InfLLM/StreamingLLM): query-aware top-k
    # PLUS the attention-sink page and a small local/recent window.
    def mk(label, **kw):
        return label, SparseConfig(page_size=PAGE_SIZE, backend="native", **kw)

    # The decisive 2x2: does the query-aware MIDDLE (top-k) matter, on top of the
    # sink+recent scaffold that autoregression needs?
    configs = [
        mk("topk-pure    k=.25", k_frac=0.25, mode="topk"),               # no scaffold -> breaks
        mk("streamLLM(sink+rec) .25", k_frac=0.25, mode="recent", include_sink=True),  # scaffold, NO query middle
        mk("quest(topk+sink+r2).10", k_frac=0.10, mode="topk", include_sink=True, recent_pages=2),
        mk("quest(topk+sink+r2).25", k_frac=0.25, mode="topk", include_sink=True, recent_pages=2),
    ]
    depths = [0.15, 0.85]
    print(f"\nmodel={MODEL}  page_size={PAGE_SIZE}  code={CODE}\n")
    print("  hit = needle recalled (free greedy gen)")
    print("  top1/KL/cos = teacher-forced SPARSE decode logits vs dense (top1 & KL are honest; cos is lenient)")
    print("  KVread = SELECTION fraction (what an in-graph kernel COULD skip; this prototype re-reads 100%)\n")

    for depth in depths:
        enc, pos, nsent = build_prompt(tok, depth)
        n_tok = enc["input_ids"].shape[1]
        d_text, d_ids, _ = run(model, tok, enc, None)
        forced = d_ids[:10]
        ref = tf_logits(model, enc, forced, None)   # dense reference decode logits
        print(f"--- depth {depth:.2f} (sentence {pos}/{nsent}, prompt {n_tok} tok) ---")
        print(f"  dense              hit={CODE in d_text}  ans={d_text[:40]!r}")
        for label, cfg in configs:
            text, _ids, st = run(model, tok, enc, cfg)
            top1, kl, cmean, cmin = compare(tf_logits(model, enc, forced, cfg), ref)
            decoy = " DECOY!" if (DISTRACTOR in text and CODE not in text) else ""
            print(f"  {label:18s} hit={str(CODE in text):5s} top1={top1*100:3.0f}% "
                  f"KL={kl:.3f} cos={cmean:.3f}  KVread={st.frac_tokens*100:4.1f}%  "
                  f"kernel={st.kernel_used}  ans={text[:24]!r}{decoy}")
        print()

    print(f"total {time.time()-t0:.1f}s  (KVread is selection-only; prototype saves no RAM/latency)")


if __name__ == "__main__":
    main()
