"""
vs_random.py - RL vs masked random on the same test instances.

Recomputes the slide numbers that the paper only reports against CMOS:
mean cost, % change, wins, exact one-sided sign test, 95% paired bootstrap CI,
and the shifting / fatigue / delay split (all instances). Also draws the
per-instance scatter (masked random on x, RL on y) and the cost-split bars
FCFS -> masked random -> RL over all instances, each in a paper and a
large-font slide version (figures/*_slide.png). Figures use the first CSV.

Usage:
  python vs_random.py results_clear.csv
  python vs_random.py results_clear.csv results_weather.csv results_h336.csv
"""
import sys
import os
from math import comb

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RL_RED, LINE_GREY = "#D62728", "#333333"
COMP = {"Shifting": "#F7C948", "Fatigue": "#E8730C", "Delay": "#9C4310"}

# paper = journal-size figure, slide = large fonts for the presentation
STYLE = {
    "paper": dict(size=(3.0, 3.0), bars=(3.6, 2.8), font=9, tick=8, leg=7, note=7, ms=34),
    "slide": dict(size=(5.2, 5.0), bars=(6.4, 5.0), font=15, tick=13, leg=12, note=13, ms=90),
}
os.makedirs("figures", exist_ok=True)


def col(df, method, kind):
    """'RL' may be stored with the legacy 'DRL' prefix."""
    if method == "RL" and f"RL_{kind}" not in df.columns:
        return f"DRL_{kind}"
    return f"{method}_{kind}"


def sign_test_one_sided(wins, n):
    """P(at least `wins` successes in n fair coin flips). Ties are excluded."""
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def bootstrap_ci(diff, reps=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(reps, len(diff)))
    means = diff[idx].mean(1)
    return np.percentile(means, [2.5, 97.5])


def components(df, m):
    """Shifting, fatigue, delay means over ALL instances (fatigue = full - shift - delay)."""
    full, sh, de = (df[col(df, m, k)] for k in ("full", "shift", "delay"))
    return sh.mean(), (full - sh - de).mean(), de.mean()


def pct(new, old):
    return 100 * (new - old) / old


def report(path):
    df = pd.read_csv(path)
    rl, rnd = df[col(df, "RL", "obj")].to_numpy(), df["Random_obj"].to_numpy()
    diff = rnd - rl                                   # > 0 means RL is cheaper
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    n = wins + losses                                 # ties dropped
    lo, hi = bootstrap_ci(diff)

    print(f"\n=== {path}  ({len(df)} instances)")
    print(f"mean cost   RL {rl.mean():.1f}   masked random {rnd.mean():.1f}   "
          f"change {pct(rl.mean(), rnd.mean()):+.1f}%")
    print(f"wins        RL cheaper on {wins} of {len(df)}"
          f"  (losses {losses}, ties {len(df) - n})")
    print(f"sign test   p = {sign_test_one_sided(wins, n):.2e}  (one-sided, exact)")
    print(f"mean diff   {diff.mean():.1f}   95% bootstrap CI [{lo:.1f}, {hi:.1f}]")
    try:
        (s_r, f_r, d_r), (s_q, f_q, d_q) = components(df, "RL"), components(df, "Random")
        print(f"shifting    {s_q:.1f} -> {s_r:.1f}  ({pct(s_r, s_q):+.0f}%)")
        print(f"fatigue     {f_q:.1f} -> {f_r:.1f}  ({pct(f_r, f_q):+.0f}%)")
        print(f"delay       {d_q:.1f} -> {d_r:.1f}  ({pct(d_r, d_q):+.0f}%)")
        print(f"check: components sum RL {s_r + f_r + d_r:.1f}, random {s_q + f_q + d_q:.1f}"
              f"  (should match the *_full means)")
    except KeyError as e:
        print(f"[no component split: missing column {e}]")
    return df


def scatter(df, style="paper", out="fig_scatter_vs_random"):
    st = STYLE[style]
    plt.rcParams.update({"font.size": st["font"], "axes.labelsize": st["font"],
                         "xtick.labelsize": st["tick"], "ytick.labelsize": st["tick"]})
    rlc = col(df, "RL", "obj")
    lim = max(df["Random_obj"].max(), df[rlc].max()) * 1.05
    feas = df["MILP_obj"].notna() if "MILP_obj" in df else df[rlc] > -1
    fig, ax = plt.subplots(figsize=st["size"])
    ax.plot([0, lim], [0, lim], lw=1.0 if style == "paper" else 1.6,
            color=LINE_GREY, ls="--", zorder=1)
    ax.scatter(df.loc[feas, "Random_obj"], df.loc[feas, rlc], s=st["ms"], color=RL_RED,
               edgecolors=LINE_GREY, linewidths=0.6, zorder=3, label="MILP-feasible")
    ax.scatter(df.loc[~feas, "Random_obj"], df.loc[~feas, rlc], s=st["ms"] * 1.25,
               marker="^", facecolors="white", edgecolors=RL_RED,
               linewidths=1.4 if style == "paper" else 2.0, zorder=3,
               label="dense (infeasible)")
    ax.set_xlabel("Masked random cost per instance")
    ax.set_ylabel("RL cost per instance")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.legend(frameon=False, fontsize=st["leg"])
    ax.grid(alpha=0.3, lw=0.4, zorder=0)
    fig.tight_layout()
    name = out if style == "paper" else out + "_slide"
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=400)
    plt.close(fig)
    print(f"figures/{name}.png")


def ladder_bars(df, style="paper", out="fig_decomposition_ladder"):
    """Stacked shifting/fatigue/delay over ALL instances: FCFS -> masked random -> RL.
    No MILP bound line: the bound exists only for the MILP-feasible instances."""
    st = STYLE[style]
    plt.rcParams.update({"font.size": st["font"], "axes.labelsize": st["font"],
                         "xtick.labelsize": st["font"], "ytick.labelsize": st["tick"]})
    methods = [("FCFS", "FCFS"), ("Random", "Masked\nrandom"), ("RL", "RL")]
    rows = [components(df, m) for m, _ in methods]
    sh, fa, de = (np.array(c) for c in zip(*rows))
    tot = sh + fa + de
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=st["bars"])
    w = 0.6
    ax.bar(x, sh, w, label="Shifting", color=COMP["Shifting"])
    ax.bar(x, fa, w, bottom=sh, label="Fatigue", color=COMP["Fatigue"])
    ax.bar(x, de, w, bottom=sh + fa, label="Delay (h)", color=COMP["Delay"])
    for xi, t in zip(x, tot):
        ax.text(xi, t * 1.02, f"{t:.0f}", ha="center", va="bottom",
                fontsize=st["note"], fontweight="bold")
    # step-to-step change, drawn between the bars
    for i in range(len(methods) - 1):
        ch = 100 * (tot[i + 1] - tot[i]) / tot[i]
        ax.annotate(f"{ch:+.0f}%".replace("-", "\u2212"), xy=((x[i] + x[i + 1]) / 2, max(tot[i], tot[i + 1]) * 0.80),
                    ha="center", fontsize=st["note"], color=LINE_GREY)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in methods])
    ax.set_ylabel("Mean cost (all instances)")
    ax.set_ylim(0, tot.max() * 1.15)
    ax.grid(axis="y", alpha=0.3, lw=0.4)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center",
               fontsize=st["leg"])
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    name = out if style == "paper" else out + "_slide"
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=400)
    plt.close(fig)
    print(f"figures/{name}.png   totals: " +
          ", ".join(f"{m} {t:.1f}" for (m, _), t in zip(methods, tot)))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    first = report(sys.argv[1])
    for style in ("paper", "slide"):
        scatter(first, style)
        ladder_bars(first, style)
    for p in sys.argv[2:]:
        report(p)
