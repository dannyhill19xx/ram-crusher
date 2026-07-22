"""In-process request metrics for an ops status endpoint/dashboard (the
"commercial readiness" observability gap: this sidecar had no way to see its
own health beyond /health's chunk count). Not distributed or persisted --
a single sidecar instance's in-memory counters, reset on restart. That's the
right scope for a live ops view of one box, not a billing/audit log."""
import time


class Metrics:
    def __init__(self):
        self.started_at = time.time()
        self.total_requests = 0
        self.cache_hits = 0
        self.errors = 0
        self._latency_sum = 0.0
        self._latency_count = 0

    def record(self, cached: bool, error: bool, latency_s: float = None):
        self.total_requests += 1
        if cached:
            self.cache_hits += 1
        if error:
            self.errors += 1
        if latency_s is not None:
            self._latency_sum += latency_s
            self._latency_count += 1

    def snapshot(self) -> dict:
        avg_latency = (self._latency_sum / self._latency_count) if self._latency_count else None
        hit_rate = (self.cache_hits / self.total_requests) if self.total_requests else None
        return {
            "uptime_s": round(time.time() - self.started_at, 1),
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(hit_rate, 3) if hit_rate is not None else None,
            "errors": self.errors,
            "avg_latency_s": round(avg_latency, 2) if avg_latency is not None else None,
        }
