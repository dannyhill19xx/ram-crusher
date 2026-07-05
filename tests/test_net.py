import pytest
from ramcrusher.store import ContextStore
from ramcrusher.net import PeerServer, DistributedStore


def _peer_with(text):
    s = ContextStore(chunk_tokens=20, overlap=4)
    s.ingest([text])
    return PeerServer(s).start()


FILLER = "the harbor exported salt and dried fish to northern provinces "


@pytest.fixture
def swarm():
    peers = [
        _peer_with(FILLER * 30),
        _peer_with(FILLER * 15 + " the access code for project meridian is 48213 " + FILLER * 15),
        _peer_with(FILLER * 30),
    ]
    try:
        yield peers
    finally:
        for p in peers:
            p.stop()


def test_fanout_retrieves_needle_from_the_remote_peer_that_has_it(swarm):
    ds = DistributedStore([p.url for p in swarm])
    hits = ds.retrieve_scored("access code for project meridian", k=3)
    assert len(hits) >= 1
    assert "48213" in hits[0][0].text            # needle fetched over real TCP, ranked first


def test_retrieve_returns_chunklike_objects(swarm):
    ds = DistributedStore([p.url for p in swarm])
    chunks = ds.retrieve("access code project meridian", k=2)
    assert all(hasattr(c, "text") for c in chunks)   # drop-in for ContextStore


def test_tolerates_dead_peer(swarm):
    swarm[0].stop()                               # kill a peer (simulate churn)
    ds = DistributedStore([p.url for p in swarm], timeout=1.0)
    hits = ds.retrieve_scored("access code for project meridian", k=3)
    assert "48213" in hits[0][0].text            # needle still found on a live peer, no crash


def test_all_peers_dead_returns_empty(swarm):
    for p in swarm:
        p.stop()
    ds = DistributedStore([p.url for p in swarm], timeout=1.0)
    assert ds.retrieve_scored("anything", k=3) == []
