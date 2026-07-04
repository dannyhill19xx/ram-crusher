"""Run the feasibility model: print a table across model x hardware x N,
and write roofline figures to figures/."""
from calc.model_profiles import MODELS
from calc.hardware_profiles import PROFILES
from calc.scenarios import evaluate
from calc.roofline import plot_tps_vs_n

N_GRID = [128_000, 1_000_000, 5_000_000, 30_000_000]


def print_table():
    header = f"{'model':14} {'hw':26} {'N':>11} {'kv_tier':8} {'tok/s':>14} {'interactive'}"
    print(header)
    print("-" * len(header))
    for mk, m in MODELS.items():
        for hk, hw in PROFILES.items():
            for n in N_GRID:
                r = evaluate(m, hw, n, batch=1, sparsity=1.0)
                print(f"{mk:14} {hw.name[:26]:26} {n:>11,} {r.kv_tier_name:8} "
                      f"{r.tokens_per_second:>14,.3f} {r.interactive_usable}")


def make_figures():
    plot_tps_vs_n(MODELS["dense_70b_q4"], PROFILES["consumer_gpu"], batch=1,
                  sparsities=[1.0, 0.1, 0.02], n_values=N_GRID,
                  out_path="figures/dense70b_consumer_gpu.png",
                  title="Dense 70B q4 on consumer GPU: tok/s vs N")
    plot_tps_vs_n(MODELS["ssm_3b"], PROFILES["cpu_only"], batch=1,
                  sparsities=[1.0], n_values=N_GRID,
                  out_path="figures/ssm3b_cpu_only.png",
                  title="SSM 3B on CPU-only: tok/s vs N")


if __name__ == "__main__":
    print_table()
    make_figures()
    print("\nFigures written to figures/")
