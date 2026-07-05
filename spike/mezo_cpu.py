"""MeZO — memory-efficient zeroth-order fine-tuning (Malladi 2023, arXiv:2305.17333):
train with FORWARD passes only. No backprop, no gradient tensors, no activation
graph -> training memory == inference memory. The extreme answer to the CPU
memory wall: if you can RUN the model, you can TUNE it.

Trick: estimate the directional gradient from a random perturbation z using two
forward losses, then update p -= lr*g*z, regenerating z from a stored SEED each
time so we never materialize a full-model gradient. Here we train the toy attn
model on associative recall using only forward passes, on CPU.
"""
import torch
import torch.nn as nn
from spike.hybrid_recall import Model, gen_batch

torch.manual_seed(0)
torch.set_num_threads(4)

EPS, LR, STEPS, N_PAIRS, BATCH = 1e-3, 1e-3, 6000, 4, 32
lossf = nn.CrossEntropyLoss()


def perturb(model, seed, scale):
    for p in model.parameters():
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(p.shape, generator=g)
        p.add_(scale * z)


@torch.no_grad()
def loss_on(model, x, y):
    return lossf(model(x), y).item()


@torch.no_grad()
def accuracy(model, trials=30):
    ok = tot = 0
    for _ in range(trials):
        x, y = gen_batch(BATCH, N_PAIRS)
        ok += (model(x).argmax(-1) == y).sum().item(); tot += y.numel()
    return ok / tot


def main():
    model = Model("attn")
    n = sum(p.numel() for p in model.parameters())
    acc0 = accuracy(model)
    print(f"forward-only (MeZO) training on CPU | params={n:,} | chance=0.062", flush=True)
    print(f"acc before: {acc0:.2f}", flush=True)

    with torch.no_grad():
        for step in range(STEPS):
            x, y = gen_batch(BATCH, N_PAIRS)
            seed = 1_000_003 * (step + 1) % (2**31)
            perturb(model, seed, +EPS)          # theta + eps*z
            lp = loss_on(model, x, y)
            perturb(model, seed, -2 * EPS)      # theta - eps*z
            ln = loss_on(model, x, y)
            perturb(model, seed, +EPS)          # restore theta
            g = (lp - ln) / (2 * EPS)           # scalar directional-gradient estimate
            perturb(model, seed, -LR * g)       # theta -= lr*g*z  (z regenerated from seed)
            if (step + 1) % 1500 == 0:
                print(f"  step {step+1:>5}: acc {accuracy(model):.2f}", flush=True)

    print(f"acc after : {accuracy(model):.2f}   (no backprop, no gradient storage — "
          f"trained in inference memory)", flush=True)


if __name__ == "__main__":
    main()
