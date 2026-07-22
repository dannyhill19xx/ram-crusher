from service.llm import Streamer, _messages, make_stream_fn


def test_streamer_wraps_injectable_fn_and_yields_deltas():
    fake = lambda system, context, question, max_tokens: iter(["При", "вет", "!"])
    s = Streamer(fake)
    out = list(s.stream("система", "контекст", "вопрос", max_tokens=8))
    assert "".join(out) == "Привет!"


def test_make_stream_fn_returns_callable_without_loading_model_when_injected():
    # dependency-injection seam: pass a prebuilt callable, no llama.cpp needed
    fn = make_stream_fn(injected=lambda s, c, q, m: iter(["ok"]))
    assert list(fn("s", "c", "q", 4)) == ["ok"]


def test_messages_carries_no_tenant_specific_wording():
    # _messages() is shared by every tenant/backend; it must not bake in any one
    # customer's domain framing (e.g. the old hardcoded "база клуба" phrasing) --
    # any such framing belongs in the tenant's own system_prompt, not here.
    msgs = _messages("SYSTEM RULES", "RETRIEVED CONTEXT", "вопрос?")
    assert msgs[0]["role"] == "system" and "клуба" not in msgs[0]["content"]
    assert "SYSTEM RULES" in msgs[0]["content"] and "RETRIEVED CONTEXT" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "вопрос?"}


def test_messages_omits_context_block_when_empty():
    msgs = _messages("SYSTEM RULES", "", "вопрос?")
    assert msgs[0]["content"] == "SYSTEM RULES"   # no dangling "Контекст:" header when empty
