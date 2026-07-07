from ramcrusher.store import ContextStore, Chunk


def test_chunk_has_optional_source_meta_defaults():
    c = Chunk(id=0, text="t", tokens=1, source="corpus", position=0)
    assert c.kind is None and c.ref_id is None and c.domain_id is None and c.title is None


def test_ingest_docs_carries_metadata_onto_every_chunk():
    store = ContextStore(chunk_tokens=5, overlap=0)
    store.ingest_docs([
        {"text": "первое второе третье четвертое пятое шестое",
         "kind": "event", "ref_id": "E1", "domain_id": "D1", "title": "Митап"},
    ])
    assert len(store) >= 1
    for c in store.chunks:
        assert c.kind == "event" and c.ref_id == "E1" and c.domain_id == "D1" and c.title == "Митап"
