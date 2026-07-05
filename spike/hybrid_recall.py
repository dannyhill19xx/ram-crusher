"""Train tiny SSM vs attention vs HYBRID on associative recall — on this CPU.

Associative recall is the canonical task that separates fixed-state models from
attention ("Repeat After Me", Zoology/Based): the model sees N (key,value) pairs
then a query key and must output the bound value. A fixed-size SSM state must
cram all N bindings into d dimensions and degrades as N grows; attention looks
the key up directly. The v2 thesis: a HYBRID (SSM + one attention layer) keeps
SSM efficiency AND recovers attention's recall.

Full-size training needs a GPU; this is a controlled toy trained in minutes on
CPU to demonstrate the mechanism. Pure PyTorch-CPU.
"""
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(4)

N_KEYS, N_VALS, D, STEPS, BATCH = 32, 16, 48, 1500, 64
QUERY = 0                      # token id
KEY0, VAL0 = 1, 1 + N_KEYS     # key ids [1..32], value ids [33..48]
VOCAB = 1 + N_KEYS + N_VALS


def gen_batch(batch, n_pairs):
    L = 2 * n_pairs + 2
    x = torch.zeros(batch, L, dtype=torch.long)
    y = torch.zeros(batch, dtype=torch.long)
    for b in range(batch):
        keys = torch.randperm(N_KEYS)[:n_pairs]          # distinct keys
        vals = torch.randint(0, N_VALS, (n_pairs,))
        seq = []
        for k, v in zip(keys, vals):
            seq += [KEY0 + int(k), VAL0 + int(v)]
        qi = torch.randint(0, n_pairs, (1,)).item()
        seq += [QUERY, KEY0 + int(keys[qi])]
        x[b] = torch.tensor(seq)
        y[b] = int(vals[qi])
    return x, y


class DiagSSM(nn.Module):
    """Minimal diagonal gated linear recurrence: fixed-size state, O(1)/token."""
    def __init__(self, d):
        super().__init__()
        self.a = nn.Parameter(torch.randn(d) * 0.1)
        self.wx = nn.Linear(d, d)
        self.wo = nn.Linear(d, d)
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        g = torch.sigmoid(self.a)
        h = torch.zeros(x.size(0), x.size(2))
        outs = []
        xin = self.wx(x)
        for t in range(x.size(1)):
            h = g * h + (1 - g) * xin[:, t]
            outs.append(h)
        return self.ln(x + self.wo(torch.stack(outs, dim=1)))


class Attn(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.mha = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        L = x.size(1)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)   # causal
        o, _ = self.mha(x, x, x, attn_mask=mask)
        return self.ln(x + o)


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.pos = nn.Parameter(torch.randn(1, 64, D) * 0.02)
        if kind == "ssm":
            self.blocks = nn.ModuleList([DiagSSM(D), DiagSSM(D)])
        elif kind == "attn":
            self.blocks = nn.ModuleList([Attn(D), Attn(D)])
        else:  # hybrid: SSM carries the cheap sequence flow, attention does the lookup
            self.blocks = nn.ModuleList([DiagSSM(D), Attn(D)])
        self.head = nn.Linear(D, N_VALS)

    def forward(self, x):
        h = self.emb(x) + self.pos[:, :x.size(1)]
        for b in self.blocks:
            h = b(h)
        return self.head(h[:, -1])          # predict value at the query position


def train(kind):
    m = Model(kind)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    lossf = nn.CrossEntropyLoss()
    m.train()
    for step in range(STEPS):
        n = int(torch.randint(4, 25, (1,)))          # train on 4..24 pairs
        x, y = gen_batch(BATCH, n)
        opt.zero_grad()
        loss = lossf(m(x), y)
        loss.backward()
        opt.step()
    return m


@torch.no_grad()
def evaluate(m, n_pairs, trials=20):
    m.eval()
    correct = tot = 0
    for _ in range(trials):
        x, y = gen_batch(BATCH, n_pairs)
        correct += (m(x).argmax(-1) == y).sum().item()
        tot += y.numel()
    return correct / tot


def main():
    n_params = {k: sum(p.numel() for p in Model(k).parameters()) for k in ("ssm", "attn", "hybrid")}
    pts = [4, 8, 16, 24]
    print(f"chance = {1/N_VALS:.3f} | params: " +
          ", ".join(f"{k}={v/1000:.0f}k" for k, v in n_params.items()))
    print(f"{'model':8} " + " ".join(f"acc@{n:>2}" for n in pts))
    for kind in ("ssm", "attn", "hybrid"):
        m = train(kind)
        accs = [evaluate(m, n) for n in pts]
        print(f"{kind:8} " + " ".join(f"{a:6.2f}" for a in accs), flush=True)


if __name__ == "__main__":
    main()
