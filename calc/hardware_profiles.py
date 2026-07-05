"""Hardware profiles: memory tiers (bandwidth + capacity) for target machines.

NOTE: bandwidth/capacity numbers are order-of-magnitude and MUST be
source-footnoted in SOURCES.md (Task 12). They are the parameterized,
hardware-agnostic inputs to the feasibility model, not measured values.
"""
from dataclasses import dataclass
from calc.ram_crusher_model import Tier, GiB, GB


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    compute: str        # "cpu" | "gpu"
    tiers: tuple        # fastest -> slowest


PROFILES = {
    # Single consumer GPU box: 24 GB VRAM ~ 900 GB/s; 64 GB DDR5 ~ 80 GB/s;
    # NVMe Gen4 ~ 6-7 GB/s. (PCIe4 x16 ~ 25 GB/s caps VRAM<->RAM transfer.)
    "consumer_gpu": HardwareProfile(
        name="Consumer GPU (RTX-4090-class)", compute="gpu",
        tiers=(Tier("vram", 900 * GB, 24 * GiB),
               Tier("ram",  80 * GB,  64 * GiB),
               Tier("nvme", 6 * GB,   2000 * GiB))),
    # CPU-only server: DDR5 multi-channel ~ 100 GB/s; big RAM; NVMe.
    # DEPLOY NOTE (NUMA): on MULTI-SOCKET servers the ~100 GB/s figure holds only
    # with NUMA locality. Cross-socket memory access can roughly halve effective
    # bandwidth and add latency — the dominant cost for our bandwidth-bound decode.
    # In production: pin threads AND allocations to one NUMA node
    #   numactl --cpunodebind=0 --membind=0 <server>   (or first-touch + thread affinity),
    # keep model weights + KV replicated/partitioned per node, and never let a
    # request's hot set straddle sockets. Off-heap/native buffers are the app's
    # responsibility here (the JVM's NUMA GC does not cover MemorySegment memory).
    # Single-socket boxes (incl. our measured cheap_laptop) are unaffected.
    "cpu_only": HardwareProfile(
        name="CPU-only server (DDR5, NUMA-local)", compute="cpu",
        tiers=(Tier("ram",  100 * GB, 256 * GiB),
               Tier("nvme", 6 * GB,   4000 * GiB))),
    # Apple-Silicon-style unified memory: one pool, high bandwidth, shared CPU/GPU.
    "unified_memory": HardwareProfile(
        name="Unified memory (Apple-Silicon-class)", compute="gpu",
        tiers=(Tier("unified", 400 * GB, 128 * GiB),
               Tier("nvme",    6 * GB,   2000 * GiB))),
    # Cheap laptop-class box, MEASURED in the method-C spike (SPIKE.md, 2026-07-05):
    # weight-read effective bandwidth ~28 GB/s (lower bound), 16 GB RAM, NVMe.
    # The real cliff on such a box is RAM->swap, hit far before RAM->NVMe.
    "cheap_laptop": HardwareProfile(
        name="Cheap laptop (measured, 16 GB, no GPU)", compute="cpu",
        tiers=(Tier("ram",  28 * GB, 16 * GiB),
               Tier("nvme", 6 * GB,  128 * GiB))),
}
