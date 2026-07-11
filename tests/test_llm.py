from service.llm import Streamer, make_stream_fn


def test_streamer_wraps_injectable_fn_and_yields_deltas():
    fake = lambda system, context, question, max_tokens: iter(["При", "вет", "!"])
    s = Streamer(fake)
    out = list(s.stream("система", "контекст", "вопрос", max_tokens=8))
    assert "".join(out) == "Привет!"


def test_make_stream_fn_returns_callable_without_loading_model_when_injected():
    # dependency-injection seam: pass a prebuilt callable, no llama.cpp needed
    fn = make_stream_fn(injected=lambda s, c, q, m: iter(["ok"]))
    assert list(fn("s", "c", "q", 4)) == ["ok"]
