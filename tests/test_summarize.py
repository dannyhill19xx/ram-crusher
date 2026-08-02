from service.summarize import MAP_Q, map_reduce_summarize


def _fake(system, context, question, max_tokens):
    # MAP: echo a marker of the fragment; REDUCE: report how many summaries were folded
    if question == MAP_Q:
        yield "M:" + (context.strip().split() or [""])[0]
    else:
        yield "R(" + str(context.count("\n") + 1) + ")"


def test_map_reduce_summarizes_each_then_folds():
    chunks = [{"text": f"фрагмент{i} текст дела", "page": i} for i in range(1, 21)]  # 20 chunks
    out = map_reduce_summarize(chunks, _fake, reduce_batch=8)
    assert len(out["map"]) == 20                       # mapped every chunk
    assert [m["page"] for m in out["map"]] == list(range(1, 21))  # pages preserved
    assert out["rounds"] == 2                           # 20 -> 3 -> 1 (batch 8)
    assert out["summary"].startswith("R(")              # folded to one summary


def test_single_chunk_has_no_reduce_and_keeps_page_tag():
    out = map_reduce_summarize([{"text": "один фрагмент", "page": 3}], _fake)
    assert out["rounds"] == 0 and len(out["map"]) == 1
    assert out["summary"].startswith("[стр. 3]")        # page tag on the lone mapped summary


def test_empty_and_blank_inputs():
    # `truncated` joined the result on 2026-08-02 so a summary cut off by its token ceiling can
    # be labelled instead of shown as complete. Nothing was generated here, so nothing was cut.
    assert map_reduce_summarize([], _fake) == {"summary": "", "map": [], "rounds": 0,
                                               "truncated": False}
    assert map_reduce_summarize([{"text": "   ", "page": 1}], _fake)["map"] == []


def test_accepts_raw_strings():
    out = map_reduce_summarize(["текст один", "текст два"], _fake, reduce_batch=8)
    assert len(out["map"]) == 2 and out["rounds"] == 1
