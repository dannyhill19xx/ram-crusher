from ramcrusher.store import Chunk
from ramcrusher.window import WorkingWindow, PackResult

WC = lambda s: len(s.split())   # word-count tokenizer for deterministic tests


def _chunks(n, words=5):
    return [Chunk(id=i, text=" ".join(["w"] * words), tokens=words, source="c", position=i)
            for i in range(n)]


def test_pack_keeps_top_chunks_that_fit_and_drops_rest():
    w = WorkingWindow()
    r = w.pack(system="sys", retrieved=_chunks(5, words=5), query="q",
               budget_tokens=25, count_tokens=WC)
    assert isinstance(r, PackResult)
    # reserve = 1(sys)+1(q)=2; avail=23; 5-word chunks -> 4 fit (20), 1 dropped
    assert r.kept == 4 and r.dropped == 1
    assert r.used_tokens <= 25
    assert r.within_budget is True


def test_pack_respects_relevance_order_needle_first():
    needle = Chunk(id=0, text="access code 48213", tokens=3, source="c", position=0)
    chunks = [needle] + _chunks(3, words=5)
    w = WorkingWindow()
    r = w.pack(system="answer using text", retrieved=chunks, query="code?",
               budget_tokens=12, count_tokens=WC)
    assert "48213" in r.prompt                 # top-ranked needle survives eviction
    assert r.kept >= 1 and r.dropped >= 1


def test_pack_flags_over_budget_when_system_query_too_big():
    w = WorkingWindow()
    r = w.pack(system="a b c d e", retrieved=_chunks(2), query="x y z",
               budget_tokens=4, count_tokens=WC)
    assert r.kept == 0                          # nothing fits after reserve
    assert r.within_budget is False             # honestly flags the overflow


def test_pack_priority_kept_before_retrieved():
    w = WorkingWindow()
    # reserve=2; avail=12; priority "prev turn text here" (4) -> 8 left; 5-word chunks -> keep 1
    r = w.pack(system="s", retrieved=_chunks(3, words=5), query="q",
               budget_tokens=14, count_tokens=WC, priority=["prev turn text here"])
    assert "prev turn text here" in r.prompt    # conversation memory survives before retrieved
    assert r.kept == 1 and r.dropped == 2
