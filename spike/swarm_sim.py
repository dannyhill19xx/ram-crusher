"""Swarm simulation: shards placed across peers via the consistent-hash ring,
fetched over a (modeled) network, with the SAME prefetch_iter overlap primitive
hiding network latency behind compute.

Key contrast with spike/overlap.py (NVMe): a network fetch is mostly *waiting*
(latency), which releases the GIL and does NOT contend for local memory
bandwidth — so overlap approaches the ideal ~2x here, better than the NVMe case
where the read and the matmul fought over the memory bus. This is why the
"move fewer bytes / prefetch" thesis extends cleanly to the network tier: the
network is the most expensive tier, so query-aware selection ([2]) matters MOST
there, and overlap hides what you do fetch.
"""
import time
import numpy as np
from ramcrusher.swarm import ConsistentHashRing
from ramcrusher.tiered import prefetch_iter

N_SHARDS, N_PEERS = 16, 4
NET_LATENCY = 0.025            # modeled consumer-WAN round-trip per fetch, seconds


def main():
    ring = ConsistentHashRing([f"peer{i}" for i in range(N_PEERS)])
    keys = [f"kv{i}" for i in range(N_SHARDS)]
    placement = {}
    for k in keys:
        placement.setdefault(ring.route(k), []).append(k)
    print("placement across the swarm:")
    for peer in ring.nodes():
        print(f"  {peer}: {len(placement.get(peer, []))} shards")

    def fetch(key):                      # route -> peer -> network fetch (mostly waiting)
        _peer = ring.route(key)
        time.sleep(NET_LATENCY)
        return key

    # balance compute to the fetch latency for max overlap benefit
    a = np.random.rand(900, 900).astype(np.float32)
    t = time.perf_counter(); _ = a @ a; one = time.perf_counter() - t
    reps = max(1, round(NET_LATENCY / max(one, 1e-4)))
    compute = lambda: [a @ a for _ in range(reps)] and None

    # SERIAL: fetch then compute
    t0 = time.perf_counter()
    for k in keys:
        fetch(k); compute()
    serial = time.perf_counter() - t0

    # OVERLAPPED: background thread fetches next shard (over the net) while we compute
    t0 = time.perf_counter()
    for k, _ in prefetch_iter(keys, fetch, max_ahead=3):
        compute()
    overlap = time.perf_counter() - t0

    print(f"\nnet latency {NET_LATENCY*1000:.0f} ms/fetch | {N_SHARDS} shards | compute {reps} matmul/shard")
    print(f"  SERIAL     : {serial:.2f} s")
    print(f"  OVERLAPPED : {overlap:.2f} s")
    print(f"  speedup    : {serial/overlap:.2f}x   (network wait hidden behind compute)")


if __name__ == "__main__":
    main()
