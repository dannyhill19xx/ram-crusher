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
    llm = Llama(model_path=cfg.model_path, n_ctx=cfg.n_ctx, n_threads=cfg.threads,
                logits_all=False, verbose=False)

    def _fn(prompt, max_tokens):
        for chunk in llm(prompt, max_tokens=max_tokens, temperature=0.3, top_p=0.9,
                         stream=True, stop=["</s>", "<|im_end|>"]):
            yield chunk["choices"][0]["text"]
    return _fn
