from ramcrusher.store import ContextStore, Chunk


def test_chunking_splits_and_counts():
    s = ContextStore(chunk_tokens=10)
    s.ingest(["word " * 100])   # 100 words -> ~10 chunks of ~10 tokens
    assert len(s) >= 8
    assert all(isinstance(c, Chunk) for c in s.chunks)
    assert all(c.tokens > 0 for c in s.chunks)
    assert s.chunks[0].position == 0


def test_retrieve_finds_the_needle_chunk():
    s = ContextStore(chunk_tokens=20)
    filler = "the harbor exported salt and dried fish to northern provinces. "
    corpus = filler * 200 + " The access code for project meridian is 48213. " + filler * 200
    s.ingest([corpus])
    hits = s.retrieve("what is the access code for project meridian", k=3)
    assert len(hits) == 3
    assert any("48213" in c.text for c in hits)     # needle surfaces in top-3
    assert "48213" in hits[0].text                  # and ranks first


def test_retrieve_k_bounded_and_ranked():
    s = ContextStore(chunk_tokens=10)
    s.ingest(["alpha beta gamma", "delta epsilon zeta", "alpha alpha beta"])
    hits = s.retrieve("alpha", k=2)
    assert len(hits) == 2
    assert "alpha" in hits[0].text                  # most alpha-dense chunk first
