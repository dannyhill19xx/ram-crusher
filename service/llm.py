"""Streaming generation seam. Streamer wraps any stream_fn(system, context, question, max_tokens)
-> Iterable[str] so the FastAPI app is testable with a fake and the GENERATION BACKEND is
swappable. All backends use CHAT COMPLETION with role-separated messages so the model's own chat
template (ChatML for Qwen/RuadaptQwen3) is applied — a plain-text prompt through raw completion
leaks the system prompt into the answer and loops (VM smoke-test findings). Backends
(RAG_LLM_BACKEND): inproc (llama-cpp-python) | llama-server (native C++ /v1/chat/completions) |
ollama (Go /api/chat)."""
import json
import os


# What labels the retrieved context inside the system turn. NEUTRAL by default: this string ships
# to every tenant, so naming one customer here puts their vocabulary in another's prompt. It used to
# read "Контекст из базы клуба:", which meant a lawyer asking about a contract was told the evidence
# came from a social club's database — a customer-visible defect, not a layering nicety.
DEFAULT_CONTEXT_LEAD = "Контекст:"

# ------------------------------------------------------------------ shared-prefix message layout
#
# The default layout puts the TASK-SPECIFIC rules and the document in one system turn:
#
#     [system: task rules][lead][document]   [user: question]
#
# A server that caches KV reuses the longest common PREFIX of consecutive requests. Analysing one
# document runs four passes -- summary, field extraction, risk flags, review -- with four different
# task rules, so the prefix diverges BEFORE the document and the document is re-prefilled every
# pass. On a CPU box that is the dominant cost: GigaChat3.1's own chat template alone is 1096
# tokens, and a contract is another 1000-2000.
#
# Sharing the system turn and moving the task into the user turn makes the prefix identical across
# passes, so the document is prefilled once. Measured 2026-08-05, four passes over one contract
# through llama-server with cache_prompt:
#
#     four task-specific system turns   71.2 + 45.6 + 69.3 + 68.4 = 254.5 s
#     one shared system turn            57.7 + 14.0 + 24.2 + 28.5 = 124.4 s   (-51%)
#
# The first pass still pays in full; the rest ride the cache. The mechanism is not model-specific —
# it pays wherever the context is large relative to the answer.
#
# OFF BY DEFAULT, but not for the reason first written here. The original note claimed "the
# in-process backend has no prefix cache at all, so there it is cost without benefit". That is
# WRONG: llama_cpp.Llama._create_completion computes `eval_prefix_len = longest_token_prefix(...)`
# and evaluates only the new suffix, so one Llama object already reuses KV across calls. Measured
# in-process with Qwen on the same contract: 708 s -> 679 s from this flag alone (-4%), and
# 708 s -> 431 s once paired with a single-pass summary (-39%) -- close to the -40% seen through
# llama-server. Most of that comes from making FEWER calls, not from cache hits.
#
# It stays off because the remaining question is real: moving instructions from the system role to
# the user role can change how well a given model obeys them, and that is per-model.
SHARED_SYSTEM = ("Ты ассистент. Отвечай строго по приведённому ниже тексту, без домыслов. "
                 "Задачу тебе поставят в сообщении пользователя.")


def _prefix_sharing() -> bool:
    return os.getenv("RAG_SHARED_PREFIX", "").strip().lower() in {"1", "true", "yes", "on", "да"}


def _messages(system, context, question, context_lead=DEFAULT_CONTEXT_LEAD):
    """system rules + retrieved context as the SYSTEM turn (grounding), the question as USER.

    Under RAG_SHARED_PREFIX the system turn becomes a constant, and the caller's task rules move to
    the head of the user turn, so consecutive passes over one document share a cacheable prefix.
    Same information either way — only which role carries it changes.
    """
    lead = context_lead or DEFAULT_CONTEXT_LEAD
    if _prefix_sharing():
        sys = SHARED_SYSTEM if not context else f"{SHARED_SYSTEM}\n\n{lead}\n{context}"
        user = f"{system}\n\n{question}" if system else question
        return [{"role": "system", "content": sys}, {"role": "user", "content": user}]
    sys = system if not context else f"{system}\n\n{lead}\n{context}"
    return [{"role": "system", "content": sys}, {"role": "user", "content": question}]


class Streamer:
    def __init__(self, stream_fn):
        self._fn = stream_fn

    def stream(self, system, context, question, max_tokens):
        for delta in self._fn(system, context, question, max_tokens):
            if delta:
                yield delta


def parse_sse_data(line):
    """Extract the JSON object from an SSE `data:` line; None for other/keepalive/[DONE] lines."""
    line = (line or "").strip()
    if not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except Exception:
        return None


def make_stream_fn(injected=None, cfg=None):
    """Return a stream_fn. `injected` wins (tests/custom). Else dispatch on cfg.llm_backend."""
    if injected is not None:
        return injected
    backend = getattr(cfg, "llm_backend", "inproc")
    if backend == "llama-server":
        return _llama_server_stream_fn(cfg)
    if backend == "ollama":
        return _ollama_stream_fn(cfg)
    return _inproc_stream_fn(cfg)


def make_token_counter(cfg):
    """Return `count(text) -> int` using the MODEL'S OWN tokenizer, or None if unavailable.

    Loads the GGUF with `vocab_only=True`: measured 1.08 s and 89 MB RSS for the 3B on the dev
    box (no weights are read), so an exact token count is affordable even on the swap-0 target
    — and it is backend-independent, unlike reaching into the llama-server process.

    Why exact counts matter: the retrieval budget decides how much text enters the prompt, and
    prefill is linear in real tokens. A budget enforced in whitespace words admits ~3x its
    stated token count on Russian, which silently triples TTFT (see service/rag.py).
    """
    path = getattr(cfg, "model_path", None)
    if not path:
        return None
    try:
        from llama_cpp import Llama
        vocab = Llama(model_path=path, vocab_only=True, verbose=False)
    except Exception as ex:
        print(f"[rag] exact token counting unavailable ({ex}); budget stays in its "
              f"configured unit", flush=True)
        return None

    def _count(text):
        return len(vocab.tokenize(text.encode("utf-8"), add_bos=False))
    return _count


def resolve_budget_unit(cfg):
    """cfg.budget_unit -> (token_count_fn, tokens_per_word) for service.rag.retrieve_and_pack.

    Falls back from "exact" to a calibrated ratio if no tokenizer can be loaded, so a missing
    GGUF degrades the budget's ACCURACY without changing its unit by 3x behind the operator's
    back. An unrecognised value is a configuration error and raises rather than silently
    picking a unit.
    """
    unit = (getattr(cfg, "budget_unit", "exact") or "exact").strip().lower()
    if unit == "words":
        return None, None
    if unit == "exact":
        counter = make_token_counter(cfg)
        if counter is not None:
            return counter, None
        from service.rag import RU_TOKENS_PER_WORD_FALLBACK
        print(f"[rag] budget_unit=exact but no tokenizer; using the measured RU ratio "
              f"{RU_TOKENS_PER_WORD_FALLBACK}x instead of raw words", flush=True)
        return None, RU_TOKENS_PER_WORD_FALLBACK
    try:
        ratio = float(unit)
    except ValueError:
        raise ValueError(f"RAG_BUDGET_UNIT must be 'exact', 'words' or a float, got {unit!r}")
    if ratio <= 0:
        raise ValueError(f"RAG_BUDGET_UNIT ratio must be > 0, got {ratio}")
    return None, ratio


def _inproc_stream_fn(cfg):
    lead = getattr(cfg, "context_lead", DEFAULT_CONTEXT_LEAD)
    from llama_cpp import Llama
    draft = None
    if getattr(cfg, "prompt_lookup_tokens", 0):
        try:
            from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
            draft = LlamaPromptLookupDecoding(num_pred_tokens=cfg.prompt_lookup_tokens)
        except Exception as ex:
            print(f"[rag] prompt-lookup unavailable, plain decode: {ex}", flush=True)
    llm = Llama(model_path=cfg.model_path, n_ctx=cfg.n_ctx, n_threads=cfg.threads,
                n_threads_batch=getattr(cfg, "threads_batch", cfg.threads),
                chat_format=(getattr(cfg, "chat_format", "chatml") or None),
                draft_model=draft, logits_all=False, verbose=False)

    def _fn(system, context, question, max_tokens):
        for chunk in llm.create_chat_completion(
                messages=_messages(system, context, question, lead), max_tokens=max_tokens,
                temperature=0.2, top_p=0.9, repeat_penalty=1.1, stream=True):
            piece = chunk["choices"][0].get("delta", {}).get("content")
            if piece:
                yield piece
    return _fn


def _llama_server_stream_fn(cfg):
    """Native llama.cpp server, OpenAI-compatible /v1/chat/completions (server applies the
    model's chat template). cache_prompt reuses the static prefix KV across requests server-side."""
    lead = getattr(cfg, "context_lead", DEFAULT_CONTEXT_LEAD)
    import httpx
    url = cfg.llm_url.rstrip("/") + "/v1/chat/completions"

    def _fn(system, context, question, max_tokens):
        body = {"messages": _messages(system, context, question, lead), "max_tokens": max_tokens,
                "temperature": 0.2, "top_p": 0.9, "stream": True, "cache_prompt": True}
        with httpx.stream("POST", url, json=body, timeout=600.0) as r:
            for line in r.iter_lines():
                d = parse_sse_data(line)
                if d is None:
                    continue
                try:
                    piece = d["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, TypeError):
                    piece = None
                if piece:
                    yield piece
    return _fn


def _ollama_stream_fn(cfg):
    """Ollama (Go) /api/chat (NDJSON: one JSON object per line; applies the model template)."""
    lead = getattr(cfg, "context_lead", DEFAULT_CONTEXT_LEAD)
    import httpx
    url = cfg.llm_url.rstrip("/") + "/api/chat"

    def _fn(system, context, question, max_tokens):
        body = {"model": getattr(cfg, "ollama_model", cfg.model_key),
                "messages": _messages(system, context, question, lead), "stream": True,
                "options": {"num_predict": max_tokens, "temperature": 0.2, "top_p": 0.9}}
        with httpx.stream("POST", url, json=body, timeout=600.0) as r:
            for line in r.iter_lines():
                line = (line or "").strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                piece = (d.get("message") or {}).get("content")
                if piece:
                    yield piece
                if d.get("done"):
                    break
    return _fn
