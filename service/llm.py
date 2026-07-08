"""Streaming generation seam. Streamer wraps any stream_fn(prompt, max_tokens)->Iterable[str]
so the FastAPI app is testable with a fake. LlamaCppStreamer is the production impl
(llama-cpp-python, Qwen2.5 Q4, AVX-512) with a cached system-prompt prefix for faster TTFT."""


class Streamer:
    def __init__(self, stream_fn):
        self._fn = stream_fn

    def stream(self, prompt, max_tokens):
        for delta in self._fn(prompt, max_tokens):
            if delta:
                yield delta


def make_stream_fn(injected=None, cfg=None):
    """Return a stream_fn. If `injected` is given, use it (tests / custom backends).
    Otherwise build a llama-cpp-python backend from cfg (imported lazily)."""
    if injected is not None:
        return injected
    from llama_cpp import Llama
    # Prompt-lookup (n-gram) decoding: drafts spans directly from the prompt with no extra
    # model and no RAM — lossless (exact verification) and well-suited to RAG, where the
    # answer often echoes retrieved Russian text (spec NOW-5). 0 disables.
    draft = None
    if getattr(cfg, "prompt_lookup_tokens", 0):
        try:
            from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
            draft = LlamaPromptLookupDecoding(num_pred_tokens=cfg.prompt_lookup_tokens)
        except Exception as ex:                       # degrade to plain decode, don't crash
            print(f"[rag] prompt-lookup unavailable, plain decode: {ex}", flush=True)
    llm = Llama(model_path=cfg.model_path, n_ctx=cfg.n_ctx, n_threads=cfg.threads,
                n_threads_batch=getattr(cfg, "threads_batch", cfg.threads),
                draft_model=draft, logits_all=False, verbose=False)
    # Tight stops: Qwen chat markers + role turns that otherwise let a small model ramble
    # past the answer or code-switch (we observed 7B drifting to Chinese).
    stops = ["<|im_end|>", "<|im_start|>", "</s>", "\nВопрос:", "\nuser", "\nassistant", "\nQuestion:"]

    def _fn(prompt, max_tokens):
        for chunk in llm(prompt, max_tokens=max_tokens, temperature=0.2, top_p=0.9,
                         repeat_penalty=1.1, stream=True, stop=stops):
            yield chunk["choices"][0]["text"]
    return _fn
