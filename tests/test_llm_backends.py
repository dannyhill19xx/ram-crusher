from service.llm import parse_sse_data, make_stream_fn


def test_parse_sse_data_extracts_json_and_ignores_noise():
    assert parse_sse_data('data: {"content": "прив", "stop": false}') == {"content": "прив", "stop": False}
    assert parse_sse_data("data: [DONE]") is None
    assert parse_sse_data(": keepalive") is None
    assert parse_sse_data("") is None
    assert parse_sse_data("event: x") is None
    assert parse_sse_data("data: not-json") is None


def test_injected_backend_still_wins():
    # the app/tests path is unaffected by the backend seam
    fn = make_stream_fn(injected=lambda s, c, q, m: iter(["ok"]))
    assert list(fn("s", "c", "q", 4)) == ["ok"]
