"""
stats.py — statistics for the paper.

Usage examples:

  # significance on the selected seed's test results
  python stats.py --csv results_clear.csv

  # 8-seed robustness table (selected seed's CSV can be among them)
  python stats.py --csv results_clear.csv \
      --seed-csvs results_clear.csv results_s2_backup/results_clear.csv \
                  results_test_s0.csv results_test_s3.csv \
                  results_test_s4.csv results_test_s5.csv \
                  results_test_s6.csv results_test_s7.csv

  # normalized load-regime table (cost per vessel visit, unserved rate)
  python stats.py --csv results_clear.csv \
      --regimes results_h168.csv results_clear.csv results_h336.csv \
      --regime-labels "168h (sparse)" "240h (nominal)" "336h (saturated)"
"""

import argparse
import numpy as np
import pandas as pd

METHODS = ["FCFS", "EDD", "SPT", "URGENT", "Random", "Greedy", "DRL"]


def per_method_table(df):
    print(f"\nPer-method over {len(df)} instances (mean ± std):")
    for m in METHODS:
        col = f"{m}_obj"
        if col in df:
            print(f"  {m:7s} {df[col].mean():8.1f} ± {df[col].std():6.1f}")
    if "MILP_obj" in df:
        feas = df["MILP_obj"].dropna()
        print(f"  MILP    {feas.mean():8.1f} ± {feas.std():6.1f} "
              f"(on {len(feas)} feasible instances)")


def wilcoxon_drl_vs_greedy(df):
    d = (df["Greedy_obj"] - df["DRL_obj"]).to_numpy()
    print(f"\nPaired DRL vs Greedy over {len(d)} instances "
          f"(positive = DRL better): wins {np.sum(d > 0)}, "
          f"losses {np.sum(d < 0)}, ties {np.sum(d == 0)}")
    try:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(d, alternative="greater")
        print(f"  One-sided paired Wilcoxon signed-rank: "
              f"W = {stat:.1f}, p = {p:.2e}")
    except ImportError:
        from math import comb
        n = int(np.sum(d != 0))
        k = int(np.sum(d > 0))
        p = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
        print(f"  (scipy not installed; exact paired sign test) "
              f"k = {k}/{n}, p = {p:.2e}")
        print("  -> pip install scipy for the Wilcoxon version "
              "used in the paper.")


def bootstrap_ci(df, n_boot=100_000, seed=0):
    d = (df["Greedy_obj"] - df["DRL_obj"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\nMean cost difference Greedy - DRL: {d.mean():.1f}")
    print(f"  95% paired-bootstrap CI: [{lo:.1f}, {hi:.1f}] "
          f"({n_boot} resamples)")


def across_seeds(paths):
    """8-seed robustness table: per-seed DRL test mean, wins vs Greedy,
    overall mean ± std, best/worst seed."""
    print("\n=== Seed robustness (test set) ===")
    rows = []
    for p in paths:
        df = pd.read_csv(p)
        mean = df["DRL_obj"].mean()
        wins = int((df["DRL_obj"] < df["Greedy_obj"]).sum())
        rows.append((p, mean, wins, len(df)))
        print(f"  {p:45s} DRL mean {mean:7.1f}   "
              f"wins vs CMH {wins}/{len(df)}")
    means = np.array([r[1] for r in rows])
    print(f"\n  Across {len(means)} seeds: {means.mean():.1f} "
          f"± {means.std(ddof=1):.1f}")
    best = rows[int(np.argmin(means))]
    worst = rows[int(np.argmax(means))]
    print(f"  Best seed:  {best[0]} ({best[1]:.1f})")
    print(f"  Worst seed: {worst[0]} ({worst[1]:.1f})")
    g = pd.read_csv(paths[0])["Greedy_obj"].mean()
    print(f"  All-seed mean improvement vs CMH ({g:.1f}): "
          f"{100 * (1 - means.mean() / g):.1f}%  "
          f"(worst seed: {100 * (1 - means.max() / g):.1f}%)")


def regimes_table(paths, labels):
    """Normalized load-regime table: cost per vessel visit and
    unserved rate per method per regime."""
    print("\n=== Load regimes (normalized) ===")
    for p, lab in zip(paths, labels):
        df = pd.read_csv(p)
        total_visits = df["n_vessels"].sum()
        print(f"\n  {lab}  ({len(df)} instances, "
              f"{total_visits} vessel visits, "
              f"mean {df['n_vessels'].mean():.1f}/instance)")
        for m in METHODS:
            if f"{m}_obj" not in df:
                continue
            cpv = df[f"{m}_obj"].sum() / total_visits
            line = f"    {m:7s} cost/visit {cpv:7.2f}"
            ucol = f"{m}_unserved"
            if ucol in df:
                rate = 100 * df[ucol].sum() / total_visits
                line += f"   unserved rate {rate:5.2f}%"
            print(line)
        if f"DRL_obj" in df and f"Greedy_obj" in df:
            imp = 100 * (1 - df["DRL_obj"].sum() / df["Greedy_obj"].sum())
            print(f"    -> DRL improvement vs CMH: {imp:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True,
                    help="primary test CSV (selected seed)")
    ap.add_argument("--seed-csvs", nargs="+", default=None,
                    help="one test CSV per trained seed")
    ap.add_argument("--regimes", nargs="+", default=None,
                    help="CSVs for load regimes, sparse->saturated")
    ap.add_argument("--regime-labels", nargs="+", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    per_method_table(df)
    wilcoxon_drl_vs_greedy(df)
    bootstrap_ci(df)
    if args.seed_csvs:
        across_seeds(args.seed_csvs)
    if args.regimes:
        labels = args.regime_labels or args.regimes
        regimes_table(args.regimes, labels)