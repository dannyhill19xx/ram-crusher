import time
from ramcrusher.tiered import ShardStore, prefetch_iter


def test_shard_store_roundtrip(tmp_path):
    s = ShardStore(str(tmp_path))
    p = s.put("k0", b"hello world")
    assert s.get("k0") == b"hello world"
    assert s.size("k0") == 11
    assert p.endswith("k0.shard")


def test_prefetch_iter_yields_in_order_and_complete():
    keys = [f"k{i}" for i in range(6)]
    load = lambda k: k.upper()
    out = list(prefetch_iter(keys, load, max_ahead=2))
    assert out == [(k, k.upper()) for k in keys]


def test_prefetch_reads_ahead_of_consumer():
    keys = [f"k{i}" for i in range(6)]
    loaded = []
    load = lambda k: (loaded.append(k), k)[1]
    seen = []
    for key, _ in prefetch_iter(keys, load, max_ahead=2):
        # by the time we receive item i, the worker has already loaded past it
        seen.append(key)
        if len(seen) == 2:
            assert len(loaded) > len(seen)      # read-ahead happened
    assert loaded == keys                        # everything loaded, in order


def test_prefetch_early_stop_does_not_hang():
    keys = [f"k{i}" for i in range(100)]
    load = lambda k: k
    got = []
    for key, _ in prefetch_iter(keys, load, max_ahead=2):
        got.append(key)
        if len(got) == 3:
            break                                # abandon the generator early
    # if the worker thread deadlocked on a full queue, this test would hang
    assert got == ["k0", "k1", "k2"]
