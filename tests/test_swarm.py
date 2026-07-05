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
