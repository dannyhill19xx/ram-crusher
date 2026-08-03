"""The benchmark suites. Each returns {metric: summary} via store.summarize().

Deliberate split by dependency weight, so the cheap gate always runs:

- `retrieval` — pure-python, no model, no network. Runs in CI and in every daily loop.
  Measures the QUALITY gate (recall@3, MRR) and retrieval latency on the established
  10-query RU golden set from spike/atlanty_retrieval_eval.py (reused on purpose: the
  published 0.70 -> 1.00 numbers in docs/POSITIONING-AND-FOCUS.md are on that set, so
  new records stay comparable to the record instead of starting a fresh scale).
- `tokenizer` — tokens-per-Russian-word. A pure-CPU-cost lever: fertility multiplies BOTH
  prefill and decode for Russian text, so it belongs in the speed record even though no
  generation happens. Needs `transformers` + network on first use; skipped otherwise.
- `gen` — prefill/decode tok/s vs context length via llama-cpp-python. Needs a GGUF.
- `e2e` — TTFT and full-answer latency through the real retrieve->pack->generate path.
  This is the only number a user actually feels; the others explain it.
"""
import gc
import time

from . import store


def _timer():
    return time.perf_counter()


# --------------------------------------------------------------------------- retrieval

def run_retrieval(repeats=3, hybrid=False):
    """Index + retrieve the RU golden set. `hybrid=True` adds the dense retriever
    (fastembed download on first use) — off by default so the gate has zero network cost."""
    from spike.atlanty_retrieval_eval import CORPUS, GOLD
    from integrations.atlanty.etl import build_docs
    from service.rag import build_index, retrieve_and_pack

    docs = build_docs(CORPUS)
    embed_fns = None
    if hybrid:
        from service.embed import make_embedder           # ONNX, CPU
        embed_fns = make_embedder()

    index_s, retrieve_ms, recalls, mrrs = [], [], [], []
    for _ in range(repeats):
        gc.collect()
        t0 = _timer()
        idx = build_index(docs, embed_fns=embed_fns)
        index_s.append(_timer() - t0)

        t0 = _timer()
        hits3 = mrr = 0.0
        for q, gold in GOLD:
            _, links = retrieve_and_pack(idx, q, domain=[], fresh=False, budget_tokens=400,
                                         retrieve_k=20, rerank_top=5)
            order = [l["ref_id"] for l in links]
            rank = next((i + 1 for i, r in enumerate(order) if r in gold), 0)
            hits3 += 1.0 if (gold & set(order[:3])) else 0.0
            mrr += (1.0 / rank) if rank else 0.0
        elapsed = _timer() - t0
        retrieve_ms.append(elapsed * 1000.0 / len(GOLD))
        recalls.append(hits3 / len(GOLD))
        mrrs.append(mrr / len(GOLD))

    return {
        "index_s": store.summarize(index_s, higher_is_better=False),
        "retrieve_ms": store.summarize(retrieve_ms, higher_is_better=False),
        # Quality is DETERMINISTIC here, so best==median==worst; it is summarized the same
        # way anyway so a future non-deterministic retriever (sampled dense, ANN index)
        # does not silently start reporting a lucky best-of-N as the gate value.
        "recall_at_3": store.summarize(recalls, higher_is_better=True),
        "mrr": store.summarize(mrrs, higher_is_better=True),
    }


# --------------------------------------------------------------------------- tokenizer

_RU_SAMPLE = (
    "Клуб «Атланты» объединяет предпринимателей и топ-менеджеров для обмена опытом. "
    "В четверг в девятнадцать часов в Москве пройдёт митап по нетворкингу для резидентов, "
    "спикер — Анна Иванова, тема выступления: как выстраивать полезные деловые связи. "
    "Эксперт по венчурным инвестициям помогает участникам клуба готовить раунды."
)


def run_tokenizer(model_id, repeats=1):
    """tokens-per-RU-word for `model_id`. Lower is strictly faster for Russian on CPU:
    fertility scales prefill AND decode, so halving it is worth roughly as much as
    doubling kernel throughput — and costs nothing at runtime."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    words = len(_RU_SAMPLE.split())
    ratios = []
    for _ in range(repeats):
        ratios.append(len(tok.encode(_RU_SAMPLE)) / words)
    return {"tokens_per_word": store.summarize(ratios, higher_is_better=False)}


# --------------------------------------------------------------------------- generation

def _filler_tokens(llm, n):
    base = llm.tokenize(("Резиденты клуба обсуждают инвестиции и нетворкинг. " * 200).encode(),
                        add_bos=True)
    while len(base) < n + 8:
        base = base + base
    return base[:n]


_KV_TYPES = {"f16": 1, "q8_0": 8, "q4_0": 2}      # GGML_TYPE_F16 / Q8_0 / Q4_0


def run_gen(model_path, ctx_tokens=512, gen_tokens=32, threads=None, repeats=2,
            n_ctx=None, flash_attn=True, threads_batch=None, n_batch=None, n_ubatch=None,
            kv_type=None, engine="python", llama_bench_bin=None, extra_args=()):
    """Prefill/decode throughput at a fixed context length.

    Reports TTFT alongside tok/s because TTFT is the felt number and prefill tok/s is the
    explanation for it. `threads=None` -> physical cores (measured optimum, see
    fingerprint.cpu_count_physical). Repeats reuse ONE loaded model: model load is a
    separate cost, and folding it in would mask kernel changes behind mmap/page-cache luck.

    The knobs are exposed (rather than fixed at the project defaults) because decode and
    prefill are bound by DIFFERENT resources on CPU — decode by memory bandwidth, prefill
    by arithmetic — so their optimal thread counts and batch shapes are not the same
    number, and the optimum moves with the box. `bench sweep` searches this grid.

    `engine="native"` shells out to the official `llama-bench` binary via
    `bench.llama_bench` instead of driving `llama-cpp-python`. The Windows pip wheel is
    AVX2-only; the release binary auto-dispatches to `ggml-cpu-icelake.dll` on this CPU,
    so the two engines can differ by tens of percent on prefill for the same model on
    the same box (measured 2026-07-29: +33 % prefill via native). `extra_args` is passed
    verbatim through to `llama-bench`, which is the point — the whole reason for a native
    backend is reaching flags the python wrapper does not expose (`--load-mode`, `-fa`).
    Native does not report `ttft_s`: llama-bench reports steady-state prefill throughput,
    not first-token latency, and inventing one via `ctx / prefill_tps` would be a
    derived number pretending to be measured.
    """
    if engine == "native":
        from . import llama_bench
        return llama_bench.run_native(model_path, ctx_tokens=ctx_tokens,
                                       gen_tokens=gen_tokens, threads=threads,
                                       repeats=repeats, binary=llama_bench_bin,
                                       extra_args=extra_args)
    if engine != "python":
        raise ValueError(f"engine must be 'python' or 'native', got {engine!r}")
    from llama_cpp import Llama
    from .fingerprint import cpu_count_physical

    threads = threads or cpu_count_physical()
    threads_batch = threads_batch or threads
    n_ctx = n_ctx or max(1024, ctx_tokens + gen_tokens + 64)
    kw = {}
    if n_batch is not None:
        kw["n_batch"] = n_batch
    if n_ubatch is not None:
        kw["n_ubatch"] = n_ubatch
    if kv_type is not None:
        if kv_type not in _KV_TYPES:
            raise ValueError(f"kv_type must be one of {sorted(_KV_TYPES)}, got {kv_type!r}")
        kw["type_k"] = kw["type_v"] = _KV_TYPES[kv_type]
    llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=threads,
                n_threads_batch=threads_batch, flash_attn=flash_attn,
                logits_all=False, verbose=False, **kw)
    try:
        prompt = _filler_tokens(llm, ctx_tokens)
        prefill_tps, decode_tps, ttft = [], [], []
        for _ in range(repeats):
            llm.reset()
            gc.collect()
            t0 = _timer()
            llm.eval(prompt)
            t1 = _timer()
            for _ in range(gen_tokens):
                llm.eval([llm.sample()])
            t2 = _timer()
            prefill_tps.append(ctx_tokens / (t1 - t0))
            decode_tps.append(gen_tokens / (t2 - t1))
            ttft.append(t1 - t0)
        return {
            "prefill_tps": store.summarize(prefill_tps, higher_is_better=True),
            "decode_tps": store.summarize(decode_tps, higher_is_better=True),
            "ttft_s": store.summarize(ttft, higher_is_better=False),
        }
    finally:
        llm.close() if hasattr(llm, "close") else None
        del llm
        gc.collect()


# --------------------------------------------------------------------------- end to end

def run_e2e(model_path, question="когда митап по нетворкингу", repeats=2,
            budget_tokens=448, max_tokens=96, threads=None):
    """The felt path: retrieve -> pack -> stream, measured as TTFT (first delta) and total.

    This is the only suite whose number is a promise to a user, so it uses the real
    service seams (service.rag + service.llm), not a shortcut."""
    from spike.atlanty_retrieval_eval import CORPUS
    from integrations.atlanty.etl import build_docs
    from service.rag import build_index, retrieve_and_pack
    from service.llm import Streamer, make_stream_fn
    from service.config import RagConfig
    from .fingerprint import cpu_count_physical

    cfg = RagConfig()
    cfg.model_path = model_path
    cfg.threads = cfg.threads_batch = threads or cpu_count_physical()
    idx = build_index(build_docs(CORPUS))
    streamer = Streamer(make_stream_fn(cfg=cfg))
    system = "Отвечай кратко и только по контексту, по-русски."

    ttft, total = [], []
    for _ in range(repeats):
        context, _links = retrieve_and_pack(idx, question, domain=[], fresh=False,
                                            budget_tokens=budget_tokens, retrieve_k=20,
                                            rerank_top=5)
        gc.collect()
        t0 = _timer()
        first = None
        for delta in streamer.stream(system, context, question, max_tokens):
            if first is None:
                first = _timer()
        t1 = _timer()
        ttft.append((first or t1) - t0)
        total.append(t1 - t0)
    return {"ttft_s": store.summarize(ttft, higher_is_better=False),
            "answer_s": store.summarize(total, higher_is_better=False)}


# --------------------------------------------------------------------- answer quality

def run_answers(model_path, repeats=1, budget_tokens=448, max_tokens=128, threads=None,
                chat_format=None, backend=None, llm_url=None, exact_budget=True):
    """Grade real generated answers on the RU golden set (see bench/answers.py).

    `repeats=1` by default: generation is the expensive part, and the metrics are graded at
    temperature 0.2 so the variance that matters is between MODELS, not between reruns. Bump it
    when comparing two models whose scores land within one question of each other (1/6 = 0.17
    on this set, which is coarse — treat it as a guard against catastrophe, not a leaderboard).
    """
    from spike.atlanty_retrieval_eval import CORPUS
    from integrations.atlanty.etl import build_docs
    from service.rag import build_index, retrieve_and_pack
    from service.llm import Streamer, make_stream_fn, resolve_budget_unit
    from service.config import RagConfig
    from . import answers as A
    from .fingerprint import cpu_count_physical

    cfg = RagConfig()
    cfg.model_path = model_path
    cfg.threads = cfg.threads_batch = threads or cpu_count_physical()
    if chat_format is not None:
        cfg.chat_format = chat_format
    if backend is not None:
        cfg.llm_backend = backend
    if llm_url is not None:
        cfg.llm_url = llm_url
    cfg.budget_unit = "exact" if exact_budget else "words"
    token_fn, tpw = resolve_budget_unit(cfg)

    idx = build_index(build_docs(CORPUS))
    streamer = Streamer(make_stream_fn(cfg=cfg))
    system = ("Отвечай кратко и только по контексту, по-русски. "
              "Если в контексте нет ответа, скажи «нет информации».")

    per_run, samples = [], []
    for _ in range(repeats):
        graded = []
        for question, accepted, forbidden in A.RU_ANSWER_SET:
            context, _links = retrieve_and_pack(idx, question, domain=[], fresh=False,
                                                budget_tokens=budget_tokens, retrieve_k=20,
                                                rerank_top=5, token_count_fn=token_fn,
                                                tokens_per_word=tpw)
            answer = "".join(streamer.stream(system, context, question, max_tokens)).strip()
            graded.append(A.grade(answer, accepted, forbidden))
            samples.append({"q": question, "a": answer[:300]})
        per_run.append(A.score(graded))

    out = {}
    for metric, hib in (("answer_accuracy", True), ("ru_ratio", True),
                        ("false_abstain_rate", False), ("forbidden_rate", False)):
        vals = [r[metric] for r in per_run if r[metric] is not None]
        # Aggregate with the MEDIAN, not best-of-N: for quality, best-of-N would report the
        # luckiest sampling run as the model's score. Speed uses best-of-N because interference
        # only ever makes a machine look slower; sampling can make a model look better.
        summary = store.summarize(vals, higher_is_better=hib)
        if summary is not None:
            summary["best"] = summary["median"]
        out[metric] = summary
    out["_samples"] = samples
    return out
