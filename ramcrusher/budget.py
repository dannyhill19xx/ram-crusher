"""[1] MemoryBudget: the never-swap guard.

Backed by the calibrated calc/ model. Given a RAM budget and a model, it caps
the working-context size so that weights + KV(N) + headroom never exceed the
budget — enforcing spike finding F3 (RAM->swap is the real cliff on cheap
hardware, hit far before RAM->NVMe).
"""
from calc.ram_crusher_model import ModelProfile, kv_cache_bytes


class MemoryBudget:
    def __init__(self, ram_budget_bytes, model: ModelProfile, headroom_frac=0.15):
        if not 0.0 <= headroom_frac < 1.0:
            raise ValueError("headroom_frac must be in [0, 1)")
        self.ram_budget_bytes = float(ram_budget_bytes)
        self.model = model
        self.headroom_frac = headroom_frac

    def per_token_kv_bytes(self):
        return kv_cache_bytes(self.model, n_tokens=1)

    def _kv_budget(self):
        return self.ram_budget_bytes * (1.0 - self.headroom_frac) - self.model.weight_bytes

    def max_context_tokens(self):
        per = self.per_token_kv_bytes()
        if per <= 0:                       # streaming-state model: KV doesn't grow
            return 2 ** 31 if self._kv_budget() >= 0 else 0
        return max(0, int(self._kv_budget() // per))

    def fits(self, n_tokens):
        total = self.model.weight_bytes + kv_cache_bytes(self.model, n_tokens)
        return total <= self.ram_budget_bytes * (1.0 - self.headroom_frac)
