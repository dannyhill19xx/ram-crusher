"""Contamination guard: refuse to believe a number measured on a busy box.

This module exists because of a mistake made while building this harness on 2026-07-29: a
thread sweep was run while a second benchmark was still running. The contended cell
reported 30.2 t/s prefill with a ±22% spread where a clean run of the SAME config gave
43.4 t/s — a 45% error, which is larger than most real optimizations. Without a guard the
sweep would have "discovered" that SMT threads beat physical cores by +45%, and the finding
would have been an artifact of the measurement, not a property of the machine.

Two mechanisms, both cheap:

- `wait_for_quiet()` — block until the box is actually idle (used before a run).
- `LoadWitness` — sample load DURING the run and stamp the record `contaminated: true`
  when it rose. A contaminated record is still written (throwing away data is worse) but
  it is marked, and `store.compare` callers can refuse to gate on it.

A laptop is also thermally coupled to its own history, which no guard can fix. That is why
the comparator is best-of-N (store.summarize) rather than the mean: the guard removes gross
contention, best-of-N absorbs the rest.
"""
import time

DEFAULT_QUIET_PCT = 25.0        # below this the box is "idle enough" to measure on
DEFAULT_TIMEOUT_S = 120.0


def _psutil():
    try:
        import psutil
        return psutil
    except Exception:
        return None


def cpu_load(interval=1.0):
    """System-wide CPU utilisation over `interval`. None when psutil is unavailable —
    reported as unknown, never as zero (an unknown load must not read as "clean")."""
    ps = _psutil()
    if ps is None:
        return None
    return float(ps.cpu_percent(interval=interval))


def available_ram_bytes():
    ps = _psutil()
    if ps is None:
        return None
    return int(ps.virtual_memory().available)


def wait_for_quiet(quiet_pct=DEFAULT_QUIET_PCT, timeout_s=DEFAULT_TIMEOUT_S, interval=1.0,
                   log=print):
    """Block until CPU load is under `quiet_pct`, or give up after `timeout_s`.

    Returns {"quiet": bool, "waited_s": float, "load_pct": float|None}. Giving up is not an
    error: on a machine the user is actively working on, "measure anyway and mark it" beats
    "never produce a number".
    """
    start = time.perf_counter()
    load = cpu_load(interval)
    if load is None:
        return {"quiet": False, "waited_s": 0.0, "load_pct": None, "reason": "psutil-absent"}
    while load > quiet_pct and (time.perf_counter() - start) < timeout_s:
        if log:
            log(f"[bench] box busy ({load:.0f}% > {quiet_pct:.0f}%), waiting for quiet...")
        load = cpu_load(interval)
    waited = time.perf_counter() - start
    return {"quiet": load <= quiet_pct, "waited_s": round(waited, 1), "load_pct": load}


def _own_cpu_pct(proc, n_logical, child_cache=None):
    """This process + its children, normalised to the same 0-100 scale as system CPU.

    Children matter: the `gen`/`e2e` suites run in-process, but a sweep of a native binary
    (llama-bench.exe) does its work in a child, and counting only our own threads would
    charge the child's legitimate load to "external contamination".

    `child_cache`: caller-owned mutable dict {pid: cached_process_object}. The cache is
    load-bearing, not decorative. `psutil.Process.cpu_percent(interval=None)` computes its
    delta against internal state on the SPECIFIC Python object, and `proc.children()`
    returns fresh Process instances on every call — verified 2026-08-04. So a fresh
    instance for a long-lived PID reports 0.0 (baseline establishment) every sample,
    forever, and its real load is charged to `external`. Fix: on first sight of a pid,
    prime the Process and cache the instance; on next sample, use the cached instance,
    which has a valid counter. Passing `None` preserves the pre-2026-08-04 behaviour
    (used by tests that assert the pure arithmetic in isolation).
    """
    total = proc.cpu_percent(interval=None)
    if child_cache is None:
        for child in proc.children(recursive=True):
            try:
                total += child.cpu_percent(interval=None)
            except Exception:
                continue                # a child that exited mid-sample contributes nothing
        return total / max(1, n_logical)

    live_pids = set()
    for child in proc.children(recursive=True):
        try:
            pid = child.pid
        except Exception:
            pid = id(child)             # test fakes without .pid: mirror stably
        live_pids.add(pid)
        cached = child_cache.get(pid)
        if cached is None:
            # First sight: prime this instance's counter (returns 0.0) and cache it. Its
            # real load lands on the NEXT sample, when we reuse the same instance.
            try:
                child.cpu_percent(interval=None)
            except Exception:
                continue                # dying at first sight — don't cache, don't count
            child_cache[pid] = child
            continue
        try:
            total += cached.cpu_percent(interval=None)
        except Exception:
            child_cache.pop(pid, None)  # child died — evict, don't count
            continue
    for dead_pid in [p for p in child_cache if p not in live_pids]:
        child_cache.pop(dead_pid, None) # keep the cache bounded across long runs
    return total / max(1, n_logical)


class LoadWitness:
    """Samples EXTERNAL load during a measured section.

        with LoadWitness() as w:
            ...measure...
        record["load"] = w.report()

    The distinction that matters: the benchmark itself pins every core, so raw system CPU
    is ~100% during any honest run. Contamination is therefore defined as system load minus
    this process tree's own load — work by SOMEBODY ELSE. Sampling happens on a daemon
    thread so it costs the measured section nothing but one interpreter tick per interval.
    """

    def __init__(self, quiet_pct=DEFAULT_QUIET_PCT, sample_interval=1.0):
        self.quiet_pct = quiet_pct
        self.sample_interval = sample_interval
        self.samples = []               # external load %, one per interval
        self.dropped_samples = 0        # sightings-of-new-children; see sample_once
        self.ram_before = None
        self.ram_after = None
        self._child_cache = {}          # pid -> primed psutil.Process (see _own_cpu_pct)
        self._stop = None
        self._thread = None

    def sample_once(self, ps, proc, n_logical):
        """Take one external-load sample and record it. Split out from the polling loop so
        the arithmetic (external = system - own-tree, clamped at 0) is testable without
        threads — the arithmetic is the part that can be wrong.

        Returns the recorded external % — or None when the sample was dropped because a
        new child process was seen for the first time. Dropping is honest: the system
        reading over the sample_interval includes that child's real work, but psutil's
        first cpu_percent() for a never-tracked Process instance returns a 0.0 baseline,
        so this sample's `own` would systematically under-count and `external` over-
        attribute. The instance is cached in `_child_cache`; the next sample reads it
        correctly.
        """
        system = ps.cpu_percent(interval=self.sample_interval)
        cache_size_before = len(self._child_cache)
        try:
            own = _own_cpu_pct(proc, n_logical, child_cache=self._child_cache)
        except Exception:
            own = 0.0                    # unmeasurable own load: attribute nothing to us
        if len(self._child_cache) > cache_size_before:
            self.dropped_samples += 1
            return None                  # newly-primed child made this sample untrustworthy
        external = max(0.0, system - own)
        self.samples.append(external)
        return external

    def _loop(self, ps, proc, n_logical):
        proc.cpu_percent(interval=None)                  # prime the per-process counters
        while not self._stop.is_set():
            self.sample_once(ps, proc, n_logical)

    def __enter__(self):
        ps = _psutil()
        self.ram_before = available_ram_bytes()
        if ps is None:
            return self
        import os
        import threading
        proc = ps.Process(os.getpid())
        n_logical = ps.cpu_count(logical=True) or 1
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, args=(ps, proc, n_logical),
                                        daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._stop is not None:
            self._stop.set()
            self._thread.join(timeout=self.sample_interval * 3)
        self.ram_after = available_ram_bytes()
        return False        # never swallow the measured section's exception

    def report(self):
        """`contaminated` is True only on POSITIVE evidence of external interference.

        No samples (psutil absent, or a section shorter than one interval) yields
        contaminated=None: the harness does not know, and reporting "clean" on no evidence
        is exactly the failure this module was written for.
        """
        if not self.samples:
            return {"contaminated": None, "reason": "no-samples",
                    "dropped_samples": self.dropped_samples,
                    "ram_available_before": self.ram_before,
                    "ram_available_after": self.ram_after}
        peak = max(self.samples)
        mean = sum(self.samples) / len(self.samples)
        return {
            "contaminated": peak > self.quiet_pct,
            "external_cpu_pct_peak": round(peak, 1),
            "external_cpu_pct_mean": round(mean, 1),
            "samples": len(self.samples),
            "dropped_samples": self.dropped_samples,
            "quiet_pct": self.quiet_pct,
            "ram_available_before": self.ram_before,
            "ram_available_after": self.ram_after,
        }
