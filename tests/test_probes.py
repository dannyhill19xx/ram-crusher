from ramcrusher.probes import build_corpus, multineedle_corpus

FILLER = "the harbor exported salt and dried fish to northern provinces "


def test_build_corpus_inserts_at_depths_in_order():
    c = build_corpus(FILLER, [("ALPHA MARK", 0.1), ("OMEGA MARK", 0.9)], target_words=200)
    assert "ALPHA MARK" in c and "OMEGA MARK" in c
    assert c.index("ALPHA MARK") < c.index("OMEGA MARK")   # earlier depth appears earlier


def test_multineedle_corpus_contains_all_values():
    needles = {"aurora": 111, "borealis": 222, "cyclone": 333}
    c = multineedle_corpus(needles, FILLER, target_words=400)
    for v in needles.values():
        assert str(v) in c
    for k in needles:
        assert k in c
