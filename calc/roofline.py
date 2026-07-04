"""Generate tok/s-vs-N roofline figures."""
import matplotlib
matplotlib.use("Agg")   # headless
import matplotlib.pyplot as plt
from calc.scenarios import evaluate


def plot_tps_vs_n(model, hw, batch, sparsities, n_values, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in sparsities:
        ys = [evaluate(model, hw, n, batch, s).tokens_per_second for n in n_values]
        ax.loglog(n_values, ys, marker="o", label=f"sparsity={s}")
    ax.axhline(10, ls="--", color="grey", label="interactive floor (10 tok/s)")
    ax.set_xlabel("context length N (tokens)")
    ax.set_ylabel("tok/s ceiling")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
