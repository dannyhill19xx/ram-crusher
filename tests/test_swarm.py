from ramcrusher.swarm import ConsistentHashRing


def test_route_is_deterministic_and_stable():
    r = ConsistentHashRing(["A", "B", "C"])
    assert r.route("hello") == r.route("hello")
    assert r.route("hello") in {"A", "B", "C"}


def test_keys_distribute_across_all_nodes():
    r = ConsistentHashRing(["A", "B", "C"], vnodes=128)
    counts = {"A": 0, "B": 0, "C": 0}
    n = 1200
    for i in range(n):
        counts[r.route(f"chunk{i}")] += 1
    for node, c in counts.items():
        assert c > n * 0.15          # each node carries a fair share (balanced placement)


def test_removing_node_moves_only_its_keys():
    r = ConsistentHashRing(["A", "B", "C"], vnodes=128)
    keys = [f"k{i}" for i in range(500)]
    before = {k: r.route(k) for k in keys}
    r.remove_node("C")
    after = {k: r.route(k) for k in keys}
    for k in keys:
        if before[k] != "C":
            assert after[k] == before[k]          # untouched nodes keep their keys
        else:
            assert after[k] in {"A", "B"}          # only C's keys are rehomed


def test_adding_node_moves_a_minority_of_keys_to_it():
    r = ConsistentHashRing(["A", "B", "C"], vnodes=128)
    keys = [f"k{i}" for i in range(600)]
    before = {k: r.route(k) for k in keys}
    r.add_node("D")
    after = {k: r.route(k) for k in keys}
    moved = [k for k in keys if before[k] != after[k]]
    assert all(after[k] == "D" for k in moved)     # keys only ever move ONTO the new node
    assert len(moved) < len(keys) * 0.5            # minimal disruption (≈1/4 expected)
    assert len(moved) > 0


def test_empty_ring_raises():
    import pytest
    with pytest.raises(ValueError):
        ConsistentHashRing([]).route("x")


def test_replicas_are_distinct_and_primary_matches_route():
    r = ConsistentHashRing(["A", "B", "C", "D"], vnodes=128)
    reps = r.replicas("shard7", 3)
    assert len(reps) == 3
    assert len(set(reps)) == 3                     # distinct physical nodes
    assert reps[0] == r.route("shard7")            # primary is the route target


def test_replicas_capped_at_node_count():
    r = ConsistentHashRing(["A", "B"], vnodes=64)
    assert set(r.replicas("x", 5)) == {"A", "B"}   # can't exceed available nodes


def test_place_replicated_covers_every_shard_R_times():
    from ramcrusher.swarm import place_replicated
    r = ConsistentHashRing(["A", "B", "C"], vnodes=128)
    shards = [f"s{i}" for i in range(12)]
    placement = place_replicated(shards, r, replication=2)   # node -> [shard_ids]
    owners = {}
    for node, sids in placement.items():
        for sid in sids:
            owners.setdefault(sid, set()).add(node)
    for sid in shards:
        assert len(owners[sid]) == 2               # every shard on exactly 2 distinct nodes
