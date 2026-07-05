"""Demonstrate the achievable CPU-training path: LoRA (parameter-efficient
fine-tuning). From-scratch full-size pretraining on one CPU is physically
impossible; ADAPTING a pretrained model is not. LoRA freezes the base and trains
tiny low-rank adapters, so gradients/optimizer state exist only for ~1% of the
params — the practical answer to the memory wall (see TRAINING.md).

Here: take a model trained on associative recall, freeze it, and adapt it to a
DOMAIN SHIFT (targets remapped by a fixed permutation) by training only a
rank-4 adapter on the head. Self-contained on the toy model; the same PEFT
applies to real models via transformers+peft.
"""
import torch
import torch.nn as nn
from spike.hybrid_recall import Model, gen_batch, N_VALS, D, train

torch.manual_seed(1)
torch.set_num_threads(4)

SHIFT = 7                       # the "new domain": target value remapped (v -> (v+7) mod N_VALS)
RANK = 4


def feats(base, x):
    h = base.emb(x) + base.pos[:, :x.size(1)]
    for b in base.blocks:
        h = b(h)
    return h[:, -1]


@torch.no_grad()
def eval_new(fwd, n_pairs=12, trials=20):
    correct = tot = 0
    for _ in range(trials):
        x, y = gen_batch(64, n_pairs)
        y_new = (y + SHIFT) % N_VALS
        correct += (fwd(x).argmax(-1) == y_new).sum().item()
        tot += y_new.numel()
    return correct / tot


def main():
    print("training base model on recall (the 'pretrained' model)...", flush=True)
    base = train("attn")
    for p in base.parameters():
        p.requires_grad_(False)                     # freeze the base
    total = sum(p.numel() for p in base.parameters())

    # LoRA adapter on the head: delta_logits = (h @ A) @ B, only A,B trainable
    A = nn.Parameter(torch.randn(D, RANK) * 0.02)
    B = nn.Parameter(torch.zeros(RANK, N_VALS))
    trainable = A.numel() + B.numel()

    def fwd(x):
        h = feats(base, x)
        return base.head(h) + (h @ A) @ B

    acc_before = eval_new(fwd)
    opt = torch.optim.Adam([A, B], lr=5e-3)
    lossf = nn.CrossEntropyLoss()
    for step in range(800):
        n = int(torch.randint(4, 20, (1,)))
        x, y = gen_batch(64, n)
        y_new = (y + SHIFT) % N_VALS
        opt.zero_grad()
        loss = lossf(fwd(x), y_new)
        loss.backward()
        opt.step()
    acc_after = eval_new(fwd)

    print(f"\nbase params        : {total:,} (frozen)")
    print(f"LoRA trainable     : {trainable:,}  ({100*trainable/total:.2f}% of the model)")
    print(f"new-task acc BEFORE: {acc_before:.2f}  (frozen base is wrong for the shifted domain)")
    print(f"new-task acc AFTER : {acc_after:.2f}  (adapted by training ~1% of params on CPU)")
    print("\n=> full-size training on CPU is infeasible from scratch, but ADAPTATION is:")
    print("   freeze a quantized base + train tiny adapters -> gradients/optimizer for ~1% only.")


if __name__ == "__main__":
    main()
