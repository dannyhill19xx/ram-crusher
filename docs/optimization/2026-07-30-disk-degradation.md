# 2026-07-30 — Can the disk degrade? Measured on this box

The question is not abstract for this project: its entire thesis is "don't swap, offload to NVMe",
which deliberately turns storage into an active memory tier (`ramcrusher/tiered.py` ShardStore,
`ramcrusher/kv_offload.py`, `RC_KV_DISK` disk-backed KV in the llama.cpp fork,
`gc_collector.py` eviction).

**First finding, before any measurement: the topic had never been considered.** A repo-wide search
for `TBW | endurance | wear | write amplification | износ` returned **zero hits** across every `.py`,
`.md`, `.c` and `.h` file. `MemoryBudget` guards RAM with a never-swap directive; there was no
equivalent awareness of the disk it swaps *to*.

Hardware: SAMSUNG MZVL2512HCJQ-00B00, 477 GB NVMe (PM9A1 class), `HealthStatus: Healthy`.
**C:, D: and E: are partitions of this one physical drive.**

---

## "Degradation" is two different things; only one of them was ever a risk

### 1. Endurance / wear — quantifiably a non-issue

Computed from this project's own measured KV sizes (`calc.kv_growing_bytes_per_token`, corrected to
f16 KV on 2026-07-29):

| model | KV per token | at 10 tok/s | per 8-hour day |
|---|---|---|---|
| Qwen2.5-7B | 56.0 KB | 0.57 MB/s | 16.5 GB |
| GigaChat3.1 MoE | 55.2 KB | 0.57 MB/s | 16.3 GB |

Against this drive's ~300 TBW rating:

| write amplification | daily writes | time to exhaust the rating |
|---|---|---|
| ×1 | 16.5 GB | ~50 years |
| ×2 | 33 GB | ~25 years |
| ×4 | 66 GB | **~12 years** |

Even at a pessimistic 4× amplification the drive outlives the hardware generation. Worth saying
plainly rather than worrying about: **wear is not the binding constraint for a single-user
interactive load.** (A multi-tenant, batch-throughput deployment is a different arithmetic and
would need re-running — the numbers above are per-second-per-user.)

### 2. Sustained-write collapse — the real mechanism, measured, and absent here

A consumer TLC drive absorbs writes into a fast SLC cache; once that fills, write speed drops to
direct-to-TLC, often by 3–5×. *That* is what would hurt a KV-offload tier: an eviction burst or a
long prefill writes gigabytes, and a cliff inside our working range would make the offload path
several times slower exactly when it is busiest.

Our worst-case burst is a full 128k-token prefill: **7.52 GB** of KV written at once (7B, f16).
So the probe was sized to bracket it (`spike/disk_sustained_write.py`, `buffering=0` + `fsync` per
64 MB chunk, so the device is measured and not the OS page cache):

| | first 512 MB | last 512 MB | worst chunk | verdict |
|---|---|---|---|---|
| 4 GB probe | 1111 MB/s | 988 MB/s | 564 MB/s | no cliff |
| **10.7 GB probe** | **1311 MB/s** | **1363 MB/s** | 664 MB/s | **no cliff** |

Throughput was flat — slightly *higher* at the end — across 10.7 GB of synchronous writes. The SLC
cache on this drive absorbs comfortably more than our worst-case burst. Cost of the probe: ~15 GB
written total, about 0.005 % of the drive's rating.

---

## What is actually unaddressed

### The pagefile shares the volume with the offload tier

`Get-CimInstance Win32_PageFileUsage` → **`E:\pagefile.sys`, 13 GB allocated, 6.1 GB peak used.**
E: is also where the models and shard stores live, on the same single physical NVMe.

So "never swap — offload to NVMe instead" offloads to **the same device the swap would use**. The
design advantage is real but narrower than the framing suggests:

- **Still true:** file-backed clean pages are reclaimed to a *file* rather than dirty-swapped;
  eviction is *controlled* (query-aware, our policy) instead of the OS thrashing; and the F3 cliff
  the project measured (1.9 → 24 tok/s after freeing RAM) was about swap *thrash*, not about the
  device being slow.
- **Not true:** there is no bandwidth advantage to claim. One flash array, one controller, one SLC
  cache, shared between our offload traffic and the OS's swap traffic. On a box where both are
  active they contend.

This does not invalidate the tiering work; it corrects a claim that was never stated carefully.

### C: is at 3 % free (3 GB of 100 GB)

Not a wear problem — an operational one. Device-level free space is fine (220 GB free of 477 GB
across all volumes, so the controller has plenty of TRIM'd blocks for garbage collection), but a
Windows system volume with 3 GB left will fail an update, a temp-file spike, or a crash dump. Worth
fixing independently of this project.

### No disk guard exists, by analogy with MemoryBudget

`MemoryBudget` refuses to allocate context that would push the box into swap. Nothing does the
equivalent for the disk: no free-space precondition before a large offload, no write-rate budget, no
awareness that the offload target is the swap target. This is now *visible* rather than fixed — see
below.

---

## What was changed

`bench/fingerprint.py` records storage facts on every run — free space per volume and whether the
OS pagefile shares that volume — and `bench run` prints a note when either looks wrong:

```
[bench] note: E: also hosts the OS pagefile — the offload tier and swap share one device,
              so 'offload instead of swap' buys control, not bandwidth
```

Deliberately a **warning, not part of `comparable_key`**: free space changes by the hour, so gating
comparability on it would mark every run incomparable, while a note tells the reader why a write-path
number may be low without discarding it. `LOW_FREE_FRACTION = 0.10`.

Also added `spike/disk_sustained_write.py` so the SLC question is re-answerable on any future box —
the answer above is a property of *this* drive and does not port. A 4 GB VM disk or a cheap QLC SSD
could well show the cliff.

11 tests pin the new fingerprint behaviour (440 total).

---

## Short answer to the question

**Wear: no — computed, ~12 years at pessimistic amplification. Sustained-write collapse: not on this
drive — measured, no cliff through 10.7 GB, past our 7.5 GB worst case. What we do *not* handle: the
offload tier shares one physical NVMe with the pagefile, and there is no disk-side guard analogous to
the RAM one. Neither is urgent on this box; both matter on the production VM, whose storage has never
been measured.**

## Next, if this thread is pursued

1. **Run the probe on the production VM.** Cloud block storage is often throughput-capped and can
   have a hard IOPS ceiling with no SLC cache at all — the place where a cliff *would* appear.
2. **A `StorageBudget` beside `MemoryBudget`**: refuse to start a large offload when free space is
   below a floor, and expose the measured write rate so an operator can see the tier's cost.
3. **Move the pagefile off the offload volume** where the deployment allows it, and measure whether
   contention was actually costing anything — currently assumed, not measured.
