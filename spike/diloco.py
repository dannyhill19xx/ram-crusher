"""DiLoCo-style distributed LoRA on 2 nodes — swarm x training (on this CPU).

Each node trains a LoRA adapter locally on its own data stream; nodes
synchronize only every H steps by averaging their adapters (the DiLoCo outer
step; FedAvg special case). Only the tiny adapter crosses the network, rarely —
communication-avoiding distributed training that tolerates slow links
(arXiv:2311.08105). This is the honest way a swarm adds training FLOP/s.

`average_adapters` is pure (torch-free) and unit-tested; the training loop is a
spike run on CPU. torch is imported lazily so importing this module stays light.

  python -m spike.diloco
"""


def average_adapters(states):
    """Average a list of adapter states elementwise. Each state is a list of
    array-likes (numpy or torch); returns the per-parameter mean."""
    if not states:
        raise ValueError("no states to average")
    return [sum(group) / len(group) for group in zip(*states)]


def main():
    import torch
    import torch.nn as nn
    from spike.hybrid_recall import Model, gen_batch, N_VALS, D

    torch.manual_seed(0)
    torch.set_num_threads(4)
    SHIFT, RANK, STEPS, N_NODES = 7, 4, 800, 2

    def feats(base, x):
        h = base.emb(x) + base.pos[:, :x.size(1)]
        for b in base.blocks:
            h = b(h)
        return h[:, -1]

    print("pretraining base (recall)...", flush=True)
    base = Model("attn")
    # quick base train so the frozen features are meaningful
    opt = torch.optim.Adam(base.parameters(), lr=2e-3)
    lossf = nn.CrossEntropyLoss()
    for _ in range(700):
        n = int(torch.randint(4, 20, (1,)))
        x, y = gen_batch(64, n)
        opt.zero_grad(); lossf(base(x), y).backward(); opt.step()
    for p in base.parameters():
        p.requires_grad_(False)

    def new_adapter():
        A = torch.randn(D, RANK) * 0.02
        B = torch.zeros(RANK, N_VALS)
        return A, B

    A0, B0 = new_adapter()                      # shared initial adapter (all nodes start here)
    adapter_params = A0.numel() + B0.numel()

    @torch.no_grad()
    def evaluate(A, B, trials=20):
        ok = tot = 0
        for _ in range(trials):
            x, y = gen_batch(64, 10)
            y_new = (y + SHIFT) % N_VALS
            logits = base.head(feats(base, x)) + (feats(base, x) @ A) @ B
            ok += (logits.argmax(-1) == y_new).sum().item(); tot += y_new.numel()
        return ok / tot

    def train_diloco(sync_every):
        nodes = []
        for _ in range(N_NODES):
            A = A0.clone().requires_grad_(True)
            B = B0.clone().requires_grad_(True)
            nodes.append((A, B, torch.optim.Adam([A, B], lr=5e-3)))
        syncs = 0
        for step in range(STEPS):
            for A, B, opt in nodes:            # each node: one local step on its own batch
                x, y = gen_batch(64, int(torch.randint(4, 20, (1,))))
                y_new = (y + SHIFT) % N_VALS
                opt.zero_grad()
                logits = base.head(feats(base, x)) + (feats(base, x) @ A) @ B
                lossf(logits, y_new).backward()
                opt.step()
            if (step + 1) % sync_every == 0:   # DiLoCo outer step: average adapters
                avgA, avgB = average_adapters([[A.data, B.data] for A, B, _ in nodes])
                for A, B, _ in nodes:
                    A.data.copy_(avgA); B.data.copy_(avgB)
                syncs += 1
        gA, gB = average_adapters([[A.data, B.data] for A, B, _ in nodes])
        acc = evaluate(gA, gB)
        comm_kb = syncs * N_NODES * adapter_params * 4 / 1024
        return acc, syncs, comm_kb

    print(f"\n2 nodes, LoRA adapter = {adapter_params} params (~{adapter_params*4/1024:.1f} KB), "
          f"{STEPS} local steps/node, task = recall+shift\n", flush=True)
    print(f"{'sync policy':22} {'syncs':>6} {'comm KB':>9} {'accuracy':>9}")
    for label, H in [("every step (frequent)", 1), ("every 25 (DiLoCo)", 25),
                     ("once at end (one-shot)", STEPS)]:
        acc, syncs, kb = train_diloco(H)
        print(f"{label:22} {syncs:>6} {kb:>9.1f} {acc:>9.2f}", flush=True)
    print("\n=> rare sync (every 25) should ~match frequent sync at ~25x less comms;")
    print("   one-shot averaging underperforms (adapters drift) -> periodic sync matters.")


if __name__ == "__main__":
    main()
