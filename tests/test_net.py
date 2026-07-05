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


def _signed_peer(text, secret):
    s = ContextStore(chunk_tokens=20, overlap=4)
    s.ingest([text])
    return PeerServer(s, secret=secret).start()


def test_signed_content_verified_and_needle_found():
    secret = "owner-key"
    peers = [_signed_peer(FILLER * 30, secret),
             _signed_peer(FILLER * 15 + " the access code for project meridian is 48213 " + FILLER * 15, secret)]
    try:
        ds = DistributedStore([p.url for p in peers], secret=secret)
        hits = ds.retrieve_scored("access code for project meridian", k=3)
        assert "48213" in hits[0][0].text        # owner-signed content verifies and is returned
    finally:
        for p in peers:
            p.stop()


def test_malicious_peer_forged_content_is_rejected():
    secret = "owner-key"
    honest = [_signed_peer(FILLER * 30, secret),
              _signed_peer(FILLER * 15 + " the access code for project meridian is 48213 " + FILLER * 15, secret)]
    # attacker injects a high-relevance FORGERY, signed with a key it doesn't own
    malicious = _signed_peer(FILLER * 10 + " the access code for project meridian is 99999 " + FILLER * 10, "WRONG-key")
    peers = honest + [malicious]
    try:
        ds = DistributedStore([p.url for p in peers], secret=secret)
        texts = " ".join(h[0].text for h in ds.retrieve_scored("access code for project meridian", k=5))
        assert "48213" in texts                   # real, owner-signed content passes
        assert "99999" not in texts               # forgery (bad signature) is dropped
    finally:
        for p in peers:
            p.stop()


from ramcrusher.reputation import PeerReputation


def test_probe_derates_lying_peer_and_promotes_honest():
    honest = _peer_with(FILLER * 10 + " the vault code for zeta is 70707 " + FILLER * 10)
    liar = _peer_with(FILLER * 10 + " the vault code for zeta is 99999 " + FILLER * 10)
    try:
        rep = PeerReputation(alpha=0.5, threshold=0.5)
        ds = DistributedStore([honest.url, liar.url], reputation=rep)
        for _ in range(3):                              # spot-check both with the known answer
            assert ds.probe(honest.url, "vault code for zeta", "70707") is True
            assert ds.probe(liar.url, "vault code for zeta", "70707") is False
        assert rep.trusted(honest.url) and not rep.trusted(liar.url)
        # real query: both peers hold a 'zeta' chunk; the derated liar's is down-weighted
        top = ds.retrieve_scored("vault code for zeta", k=2)[0][0].text
        assert "70707" in top and "99999" not in top
    finally:
        honest.stop(); liar.stop()


def test_remote_hits_carry_network_fetch_cost(swarm):
    # remote chunks must carry a >0 fetch_cost so the net-aware [2] policy can
    # weigh "is this worth an RTT?"; local chunks would be 0.
    ds = DistributedStore([p.url for p in swarm])
    hits = ds.retrieve_scored("access code for project meridian", k=3)
    assert all(c.fetch_cost > 0 for c, _ in hits)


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


def test_merge_dedups_replicated_chunks():
    # two peers hold the SAME needle chunk (replication) -> it must appear ONCE
    needle = " the access code for project meridian is 48213 "
    peers = [_peer_with(FILLER * 10 + needle + FILLER * 10) for _ in range(2)]
    try:
        ds = DistributedStore([p.url for p in peers])
        hits = ds.retrieve_scored("access code for project meridian", k=5)
        needles = [h for h in hits if "48213" in h[0].text]
        assert len(needles) == 1              # deduped across replicas
    finally:
        for p in peers:
            p.stop()


# ---- replicated resilience ----
from ramcrusher.swarm import ConsistentHashRing, place_replicated

_SHARDS = {
    "s0": FILLER * 20, "s1": FILLER * 20,
    "s2": FILLER * 10 + " the access code for project meridian is 48213 " + FILLER * 10,
    "s3": FILLER * 20,
}


def _build_replicated(node_names, R):
    ring = ConsistentHashRing(node_names)
    placement = place_replicated(list(_SHARDS), ring, R)
    servers = {}
    for node in node_names:
        st = ContextStore(chunk_tokens=20, overlap=4)
        texts = [_SHARDS[sid] for sid in placement.get(node, [])]
        if texts:
            st.ingest(texts)
        servers[node] = PeerServer(st).start()
    return ring, servers


def _found(servers, timeout=1.0):
    ds = DistributedStore([s.url for s in servers.values()], timeout=timeout)
    hits = ds.retrieve_scored("access code for project meridian", k=3)
    return bool(hits) and "48213" in hits[0][0].text


def test_replication_survives_one_peer_failure_but_not_all():
    nodes = ["p0", "p1", "p2", "p3"]
    ring, servers = _build_replicated(nodes, R=2)
    try:
        owners = ring.replicas("s2", 2)          # the two nodes holding the needle shard
        assert _found(servers)
        servers[owners[0]].stop()                # kill one replica -> re-route to the other
        assert _found(servers)
        servers[owners[1]].stop()                # kill the second replica -> needle lost
        assert not _found(servers)
    finally:
        for s in servers.values():
            s.stop()


def test_without_replication_a_single_failure_loses_data():
    nodes = ["p0", "p1", "p2", "p3"]
    ring, servers = _build_replicated(nodes, R=1)
    try:
        owner = ring.replicas("s2", 1)[0]
        assert _found(servers)
        servers[owner].stop()                    # no replica -> gone
        assert not _found(servers)
    finally:
        for s in servers.values():
            s.stop()
