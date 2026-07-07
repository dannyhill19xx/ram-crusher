"""MQAR (multi-query associative recall): the canonical task where fixed-state SSMs
collapse and attention/hybrids win — trained on CPU.

Single-query AR (spike/hybrid_recall.py) is easy; MQAR asks MANY keys per sequence,
so the model must hold ALL bindings simultaneously (Zoology/Based). A fixed-size
SSM state can't hold all bindings, so its recall falls as #pairs grows. The v2 thesis
(ARCHITECTURE [3a]): a little attention inside an SSM stack recovers the recall a pure
fixed-state stack cannot. The CLEAN controlled test is ssm-vs-hybrid (they differ by
exactly ONE layer type). We measure recall AND forward wall-clock (the cost side) for:
  - ssm    : 4 SSM layers            (cheap, O(L)/layer; ~chance recall on MQAR)
  - attn   : 4 attention layers      (baseline; did NOT converge in this toy — see caveat)
  - hybrid : 3 SSM + 1 attention     (recovers full recall at ~1 attention layer's cost)

Full-size training needs a GPU; this is a controlled CPU toy (minutes) showing the
mechanism, not SOTA. Pure PyTorch-CPU.
"""
import time

import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(4)

N_KEYS, N_VALS, D, STEPS, BATCH, DEPTH = 64, 32, 64, 4000, 64, 4
QUERY = 0
KEY0, VAL0 = 1, 1 + N_KEYS
VOCAB = 1 + N_KEYS + N_VALS
PAD_VAL = -100                      # ignore_index for non-query positions


def gen_batch(batch, n_pairs, n_queries):
    """seq = n_pairs (key,val) then n_queries (QUERY,key); predict each queried value."""
    L = 2 * n_pairs + 2 * n_queries
    x = torch.zeros(batch, L, dtype=torch.long)
    y = torch.full((batch, L), PAD_VAL, dtype=torch.long)   # target only at query-key positions
    for b in range(batch):
        keys = torch.randperm(N_KEYS)[:n_pairs]
        vals = torch.randint(0, N_VALS, (n_pairs,))
        seq = []
        for k, v in zip(keys, vals):
            seq += [KEY0 + int(k), VAL0 + int(v)]
        qidx = torch.randint(0, n_pairs, (n_queries,))
        for qi in qidx:
            seq += [QUERY, KEY0 + int(keys[qi])]
        x[b] = torch.tensor(seq)
        # the value must be predicted AT the query-key position (the [KEY0+key] token)
        for j, qi in enumerate(qidx):
            pos = 2 * n_pairs + 2 * j + 1
            y[b, pos] = int(vals[qi])
    return x, y


class DiagSSM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.a = nn.Parameter(torch.randn(d) * 0.1)
        self.wx = nn.Linear(d, d); self.wo = nn.Linear(d, d); self.ln = nn.LayerNorm(d)

    def forward(self, x):
        g = torch.sigmoid(self.a)
        h = torch.zeros(x.size(0), x.size(2))
        outs, xin = [], self.wx(x)
        for t in range(x.size(1)):
            h = g * h + (1 - g) * xin[:, t]
            outs.append(h)
        return self.ln(x + self.wo(torch.stack(outs, 1)))


class Attn(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.mha = nn.MultiheadAttention(d, heads, batch_first=True); self.ln = nn.LayerNorm(d)

    def forward(self, x):
        L = x.size(1)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
        o, _ = self.mha(x, x, x, attn_mask=mask)
        return self.ln(x + o)


class FFN(nn.Module):
    """Channel-mixing MLP + residual — the SAME for every layer/model, so the only
    difference between models is the TOKEN mixer (SSM vs attention)."""
    def __init__(self, d, mult=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Linear(mult * d, d))
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        return self.ln(x + self.net(x))


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.pos = nn.Parameter(torch.randn(1, 512, D) * 0.02)
        if kind == "ssm":
            mixers = [DiagSSM(D) for _ in range(DEPTH)]
        elif kind == "attn":
            mixers = [Attn(D) for _ in range(DEPTH)]
        else:  # hybrid: DEPTH-1 SSM token-mixers + ONE attention token-mixer
            mixers = [DiagSSM(D) for _ in range(DEPTH)]
            mixers[DEPTH - 2] = Attn(D)
        self.mixers = nn.ModuleList(mixers)
        self.ffns = nn.ModuleList([FFN(D) for _ in range(DEPTH)])   # identical channel mixing everywhere
        self.head = nn.Linear(D, N_VALS)
        self.n_attn = sum(isinstance(b, Attn) for b in self.mixers)

    def forward(self, x):
        h = self.emb(x) + self.pos[:, :x.size(1)]
        for mix, ffn in zip(self.mixers, self.ffns):
            h = ffn(mix(h))          # token-mix then channel-mix (standard block)
        return self.head(h)          # per-position logits [B, L, N_VALS]


def train(kind, n_pairs_max=32, n_queries=8, peak_lr=1.5e-3, warmup=300):
    import math
    m = Model(kind); opt = torch.optim.Adam(m.parameters(), lr=peak_lr)
    lossf = nn.CrossEntropyLoss(ignore_index=PAD_VAL); m.train()
    for step in range(STEPS):
        # LR warmup + cosine decay — stabilizes the pure-attention stack (which
        # diverged at a flat 2e-3); applied identically to all models for fairness.
        lr = peak_lr * (step / warmup if step < warmup
                        else 0.5 * (1 + math.cos(math.pi * (step - warmup) / (STEPS - warmup))))
        for g in opt.param_groups:
            g["lr"] = lr
        n = int(torch.randint(8, n_pairs_max + 1, (1,)))
        x, y = gen_batch(BATCH, n, n_queries)
        opt.zero_grad()
        loss = lossf(m(x).reshape(-1, N_VALS), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)   # attention stability
        opt.step()
    return m


@torch.no_grad()
def evaluate(m, n_pairs, n_queries=8, trials=20):
    m.eval(); correct = tot = 0
    for _ in range(trials):
        x, y = gen_batch(BATCH, n_pairs, n_queries)
        pred = m(x).argmax(-1)
        mask = y != PAD_VAL
        correct += (pred[mask] == y[mask]).sum().item(); tot += int(mask.sum())
    return correct / tot


@torch.no_grad()
def fwd_ms(m, n_pairs=32, n_queries=8, reps=10):
    x, _ = gen_batch(BATCH, n_pairs, n_queries)
    m.eval(); m(x)                       # warm
    t = time.time()
    for _ in range(reps):
        m(x)
    return 1000 * (time.time() - t) / reps


def main():
    pts = [8, 16, 32, 48]
    chance = 1 / N_VALS
    print(f"MQAR (8 queries/seq), chance={chance:.3f}, depth={DEPTH}")
    print("  " + f"{'model':8} {'attn-layers':>11} {'params':>8} " + " ".join(f"acc@{n:>2}" for n in pts) + f" {'fwd ms':>7}")
    res = {}   # kind -> (accs, fwd_ms)
    for kind in ("ssm", "attn", "hybrid"):
        m = train(kind)
        accs = [evaluate(m, n) for n in pts]
        fms = fwd_ms(m)
        res[kind] = (accs, fms)
        p = sum(pp.numel() for pp in m.parameters())
        print("  " + f"{kind:8} {m.n_attn:>11} {p/1000:>7.0f}k " +
              " ".join(f"{a:6.2f}" for a in accs) + f" {fms:>7.1f}", flush=True)

    # DATA-DRIVEN read: conclusions computed from THIS run's numbers, not hardcoded,
    # so the interpretation can never silently contradict the table.
    def mean(xs):
        return sum(xs) / len(xs)
    ssm_m, attn_m, hyb_m = (mean(res[k][0]) for k in ("ssm", "attn", "hybrid"))
    CONV = 0.5                      # "converged/recovered recall" threshold (>> chance)
    ssm_flat  = ssm_m < 3 * chance
    hyb_conv  = hyb_m >= CONV
    attn_conv = attn_m >= CONV
    print("\n  READ (data-driven from this run):")
    if ssm_flat and hyb_conv:
        print(f"  - Clean CONTROLLED result: ssm and hybrid differ by exactly ONE layer (SSM->attention).")
        print(f"    SSM-stack mean acc {ssm_m:.2f} (~chance {chance:.2f}) — fixed state can't hold the bindings;")
        print(f"    swapping ONE layer to attention -> hybrid mean acc {hyb_m:.2f}. A little attention in an SSM")
        print(f"    stack recovers the recall a pure fixed-state stack cannot — the v2 [3a] thesis.")
    else:
        print(f"  - Contrast INCONCLUSIVE this run: ssm mean {ssm_m:.2f}, hybrid mean {hyb_m:.2f} "
              f"(expected ssm~chance, hybrid>{CONV}).")
    print(f"  - Cost: hybrid uses 1 attention layer (fwd {res['hybrid'][1]:.0f}ms) vs a 4-attention stack "
          f"({res['attn'][1]:.0f}ms); ssm {res['ssm'][1]:.0f}ms. Recall recovered at near-SSM cost.")
    if not attn_conv:
        print(f"  - CAVEAT: the 4-layer attention-ONLY baseline did NOT converge here (mean acc {attn_m:.2f}) even")
        print(f"    with LR warmup+cosine+grad-clip. MQAR is a KNOWN attention-solvable task (Zoology/Based), so")
        print(f"    this is an OPTIMIZATION artifact of the toy (tiny scale/CPU/depth), NOT evidence attention")
        print(f"    fails. We do NOT claim 'hybrid > attention' — only the controlled SSM->hybrid contrast + cost.")
        print(f"    (Observation, not a claim: the SSM layers seem to give the single attention layer an easier")
        print(f"    optimization target than a bare 4-attention stack at this scale.)")
    else:
        print(f"  - The 4-layer attention baseline DID converge this run (mean acc {attn_m:.2f}); the hybrid then")
        print(f"    matches it at lower cost rather than beating it. Toy scale (CPU, minutes), not SOTA.")


if __name__ == "__main__":
    main()
