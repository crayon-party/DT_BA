"""
figures.py — paper figures for the naval berth allocation comparison.
All outputs are vector PDFs in ./figures/.

Palette: the learned policy (RL) is the only RED in any figure, so it never
blends with the baselines. The baselines form a yellow->orange gradient ordered
by performance (dispatch rules pale yellow, Random mid, Greedy deep orange).
The clairvoyant bound / MILP is neutral grey (a reference, not a competitor).

Usage:
  python figures.py curves_mean --runs runs/PPO_24 ...   # mean ± std
  python figures.py curves --runs runs/PPO_24 ... --labels "seed 0" ... --tag eval/heldout_obj
  python figures.py results --csv results_clear.csv
  python figures.py weather --clear results_clear.csv --stochastic results_weather.csv --scatter
  python figures.py weather --clear results_clear.csv --stochastic results_h336.csv \
                            --labels "240 h" "336 h" --out fig6_generalization.pdf
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
import matplotlib as mpl
mpl.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.dpi": 150,
})

# ---- Palette -----------------------------------------------------------------
# RL is the only red. Baselines: yellow -> orange gradient by performance.
# Bound/MILP: neutral grey.
RL_RED      = "#D62728"   # learned policy — the only red
GREEDY      = "#E8730C"   # deep orange (best baseline)
RANDOM      = "#F4A23A"   # mid orange
RULE_FCFS   = "#F7C948"   # yellow family (the four dispatch rules)
RULE_EDD    = "#F4D06F"
RULE_SPT    = "#EFD98B"
RULE_URGENT = "#FBE2A0"
BOUND_GREY  = "#595959"   # MILP / clairvoyant bound (reference)
LINE_GREY   = "#333333"   # parity lines, axes accents (dark, distinguishable)

COLORS = {"MILP": BOUND_GREY,
          "FCFS": RULE_FCFS, "EDD": RULE_EDD, "SPT": RULE_SPT,
          "URGENT": RULE_URGENT,
          "Random": RANDOM, "CMOS": GREEDY, "RL": RL_RED}

# Stacked-cost components (decomposition only): a warm yellow->orange->rust
# ramp, cohesive with the paper palette. Red stays exclusive to RL, so the
# deepest component is rust/brown rather than true red.
COMP = {"Shifting": "#F7C948", "Fatigue": "#E8730C", "Delay": "#9C4310"}

PAIR = (RANDOM, RL_RED)          # two-series weather/generalization bars
METHODS = ["MILP", "FCFS", "EDD", "SPT", "URGENT", "Random", "CMOS", "RL"]

VAL_BASELINES = {"CMOS": 790.0, "Random": 884.6}
REWARD_SCALE = 10.0

# Display label: data columns use the historical "DRL" prefix; we render "RL".
DISP = {"RL": "RL", "DRL": "RL"}
DISP = {"RL": "RL", "DRL": "RL", "Greedy": "CMOS"}


def _col(df, method):
    """Return the column prefix present in df for a logical method name.
    Accepts both 'RL_*' and legacy 'DRL_*'."""
    if method == "RL":
        return "RL" if "RL_obj" in df.columns else "DRL"
    return method


# ── Fig 1: learning curves ────────────────────────────────────────────────────

def fig_curves(run_dirs, labels, tag="rollout/ep_rew_mean"):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    eval_mode = tag.startswith("eval")
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for d, lab in zip(run_dirs, labels):
        acc = EventAccumulator(d, size_guidance={"scalars": 0})
        acc.Reload()
        if tag not in acc.Tags()["scalars"]:
            print(f"[warn] {d}: no {tag}; tags = {acc.Tags()['scalars']}")
            continue
        ev = acc.Scalars(tag)
        steps = np.array([e.step for e in ev])
        vals = np.array([e.value for e in ev])
        if eval_mode:
            raw, = ax.plot(steps / 1e6, vals, alpha=0.15, lw=0.6)
            ax.plot(steps / 1e6, np.minimum.accumulate(vals),
                    lw=1.6, label=lab, color=raw.get_color())
        else:
            ax.plot(steps / 1e6, vals, lw=1.3, marker="o", ms=2.5, label=lab)

    for name, obj in VAL_BASELINES.items():
        y = obj if eval_mode else -obj / REWARD_SCALE
        ax.axhline(y, ls=":", lw=0.9, color=COLORS[name])
        ax.text(0.01, y, f" {name} (val.)", fontsize=6.5,
                color=COLORS[name], va="bottom")
    ax.set_ylabel("Held-out mean objective (lower is better)"
                  if eval_mode else "Mean episode reward")
    ax.set_xlabel("Training steps (millions)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig("figures/fig_learning_curves.pdf")
    print("figures/fig_learning_curves.pdf")


# ── Fig 2: cost decomposition — four methods, Greedy-vs-RL focus ──────────────

def _policy_fatigue(df, name):
    p = _col(df, name)
    return df[f"{p}_full"] - df[f"{p}_shift"] - df[f"{p}_delay"]


def fig_decomposition(df):
    feas = df.dropna(subset=["MILP_obj"]) if "MILP_obj" in df else df
    # Only four methods: the rule variants are identical to FCFS on feasible
    # instances, so we show FCFS as their representative and foreground the
    # Greedy-vs-RL contrast that carries the headline finding.
    show = ["FCFS", "Random", "Greedy", "RL"]
    rows = []
    for m in show:
        p = _col(feas, m)
        if f"{p}_obj" in feas:
            rows.append((m, feas[f"{p}_shift"].mean(),
                         _policy_fatigue(feas, m).mean(),
                         feas[f"{p}_delay"].mean()))
    names = [DISP.get(r[0], r[0]) for r in rows]
    shift = np.array([r[1] for r in rows])
    fat = np.array([r[2] for r in rows])
    delay = np.array([r[3] for r in rows])

    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    x = np.arange(len(names))
    ax.bar(x, shift, 0.62, label="Shifting", color=COMP["Shifting"])
    ax.bar(x, fat, 0.62, bottom=shift, label="Fatigue", color=COMP["Fatigue"])
    ax.bar(x, delay, 0.62, bottom=shift + fat, label="Delay (h)",
           color=COMP["Delay"])
    if "MILP_obj" in feas:
        b = feas["MILP_obj"].mean()
        ax.axhline(b, ls="--", lw=1.1, color=BOUND_GREY)
        ax.text(len(names) - 0.5, b, " bound", ha="right", va="bottom",
                fontsize=7, color=BOUND_GREY)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Mean cost (feasible instances)")
    ax.grid(axis="y", alpha=0.3, lw=0.4)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3,
               loc="upper center", fontsize=7)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig("figures/fig_decomposition.pdf")
    print("figures/fig_decomposition.pdf")


# ── Fig 3: offline solve time vs online per-decision latency ─────────────────

def fig_latency(df):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    rlp = _col(df, "RL")
    if "MILP_time_s" in df:
        d = df.dropna(subset=["MILP_time_s"])
        ax.scatter(d["n_vessels"], d["MILP_time_s"], s=16,
                   color=BOUND_GREY, marker="o",
                   label="MILP — full-instance solve (offline)")
    if f"{rlp}_ms_per_decision" in df:
        ax.scatter(df["n_vessels"], df[f"{rlp}_ms_per_decision"] / 1e3, s=16,
                   marker="^", color=RL_RED,
                   label="RL — single decision (online)")
    if "Greedy_ms_per_decision" in df:
        ax.scatter(df["n_vessels"], df["Greedy_ms_per_decision"] / 1e3, s=16,
                   marker="s", color=GREEDY,
                   label="CMOS — Single decision (online)")
    if "FCFS_ms_per_decision" in df:
        ax.scatter(df["n_vessels"], df["FCFS_ms_per_decision"] / 1e3, s=16,
                   marker="D", color=RULE_FCFS, edgecolors=LINE_GREY,
                   linewidths=0.3,
                   label="Dispatch rules (FCFS) — single decision")
    ax.set_yscale("log")
    ax.set_xlabel("Vessels per instance")
    ax.set_ylabel("Time (s, log scale)")
    ax.legend(frameon=False, fontsize=6.5)
    ax.grid(alpha=0.3, lw=0.4, which="both")
    fig.tight_layout()
    fig.savefig("figures/fig_latency.pdf")
    print("figures/fig_latency.pdf")


# ── Fig 4: per-instance Greedy vs RL scatter ─────────────────────────────────

def fig_scatter(df):
    rlp = _col(df, "RL")
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    lim = max(df["Greedy_obj"].max(), df[f"{rlp}_obj"].max()) * 1.05
    ax.plot([0, lim], [0, lim], lw=1.0, color=LINE_GREY, ls="--", zorder=1)
    feas = df["MILP_obj"].notna() if "MILP_obj" in df else df["Greedy_obj"] > -1
    # Feasible: bold solid red with dark edge so it stands out strongly.
    ax.scatter(df.loc[feas, "Greedy_obj"], df.loc[feas, f"{rlp}_obj"],
               s=34, color=RL_RED, edgecolors=LINE_GREY, linewidths=0.6,
               zorder=3, label="MILP-feasible")
    # Infeasible (dense): red-edged open triangle to distinguish.
    ax.scatter(df.loc[~feas, "Greedy_obj"], df.loc[~feas, f"{rlp}_obj"],
               s=42, marker="^", facecolors="white", edgecolors=RL_RED,
               linewidths=1.4, zorder=3, label="dense (infeasible)")
    ax.set_xlabel("CMOS cost per instance")
    ax.set_ylabel("RL cost per instance")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3, lw=0.4, zorder=0)
    fig.tight_layout()
    fig.savefig("figures/fig_scatter.pdf")
    print("figures/fig_scatter.pdf")


# ── Fig 5 / Fig 6: robustness & generalization bars ──────────────────────────

def fig_weather(df_a, df_b, labels=("Deterministic", "Stochastic weather"),
                out="fig_weather.pdf"):
    order = ["FCFS", "EDD", "SPT", "URGENT", "Random", "Greedy", "RL"]
    methods = [m for m in order
               if f"{_col(df_a, m)}_full" in df_a and f"{_col(df_b, m)}_full" in df_b]
    disp = [DISP.get(m, m) for m in methods]

    a = [df_a[f"{_col(df_a, m)}_full"].mean() for m in methods]
    b = [df_b[f"{_col(df_b, m)}_full"].mean() for m in methods]
    a_sd = [df_a[f"{_col(df_a, m)}_full"].std() for m in methods]
    b_sd = [df_b[f"{_col(df_b, m)}_full"].std() for m in methods]

    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    x = np.arange(len(methods))
    ax.bar(x - 0.19, a, 0.38, yerr=a_sd, capsize=2, label=labels[0],
           color=PAIR[0])
    ax.bar(x + 0.19, b, 0.38, yerr=b_sd, capsize=2, label=labels[1],
           color=PAIR[1])
    ax.set_xticks(x)
    ax.set_xticklabels(disp, rotation=30, ha="right")
    ax.set_ylabel("Mean total cost")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(f"figures/{out}")
    print(f"figures/{out}")


def fig_weather_scatter(df_a, df_b):
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    methods = [m for m in ("FCFS", "Random", "Greedy", "RL")
               if f"{_col(df_a, m)}_obj" in df_a and f"{_col(df_b, m)}_obj" in df_b]
    cols = [f"{_col(df_a, m)}_obj" for m in methods]
    lim = max(df_a[cols].max().max(), df_b[cols].max().max()) * 1.05
    ax.plot([0, lim], [0, lim], lw=1.0, color=LINE_GREY, ls="--")
    marks = {"FCFS": "o", "Random": "D", "Greedy": "s", "RL": "^"}
    for m in methods:
        pa, pb = _col(df_a, m), _col(df_b, m)
        ax.scatter(df_a[f"{pa}_obj"], df_b[f"{pb}_obj"], s=15,
                   marker=marks[m], color=COLORS[m], label=DISP.get(m, m),
                   alpha=0.85, edgecolors=LINE_GREY, linewidths=0.2)
    ax.set_xlabel("Cost, deterministic")
    ax.set_ylabel("Cost, stochastic weather")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig("figures/fig_weather_scatter.pdf")
    print("figures/fig_weather_scatter.pdf")


# ── Fig 1b: learning curves, mean ± std across seeds (raw evaluations) ───────

def fig_curves_mean(run_dirs, tag="eval/heldout_obj", show_seeds=True,
                    out="fig_learning_curves_mean.pdf", best=False,
                    smooth=1, ci=False, slide=False):
    """Raw held-out evaluations (no running best): mean across seeds as one
    line with a ±1 std band. Seeds are aligned on the shared eval steps
    (every 25k); if step grids differ, values are interpolated onto the
    common range."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    curves = []
    for d in run_dirs:
        acc = EventAccumulator(d, size_guidance={"scalars": 0})
        acc.Reload()
        if tag not in acc.Tags()["scalars"]:
            print(f"[warn] {d}: no {tag}; tags = {acc.Tags()['scalars']}")
            continue
        ev = acc.Scalars(tag)
        curves.append((np.array([e.step for e in ev], float),
                       np.array([e.value for e in ev], float)))
    if not curves:
        raise SystemExit("no runs with tag " + tag)

    # common step grid: steps present in every run, else interpolate
    common = set(curves[0][0])
    for s, _ in curves[1:]:
        common &= set(s)
    if len(common) >= 0.9 * min(len(s) for s, _ in curves):
        grid = np.array(sorted(common))
        Y = np.array([v[np.isin(s, grid)] for s, v in curves])
    else:
        lo = max(s.min() for s, _ in curves)
        hi = min(s.max() for s, _ in curves)
        grid = np.linspace(lo, hi, 41)
        Y = np.array([np.interp(grid, s, v) for s, v in curves])

    if best and not tag.startswith("eval"):
        raise SystemExit("--best only makes sense for an eval/ cost tag")
    if best:   # best validation so far per seed = the checkpoint that is kept
        Y = np.minimum.accumulate(Y, axis=1)
        out = out.replace(".pdf", "_best.pdf")
    elif smooth > 1:   # trailing moving average per seed (uses only past evals)
        out = out.replace(".pdf", f"_smooth{smooth}.pdf")
        Y = np.array([[y[max(0, i - smooth + 1):i + 1].mean()
                       for i in range(len(y))] for y in Y])
    mean, sd = Y.mean(0), Y.std(0)
    n = len(Y)
    if ci:   # 95% bootstrap CI of the mean across seeds, per eval step
        rng = np.random.default_rng(0)
        boot = Y[rng.integers(0, n, size=(2000, n))].mean(1)
        lo_b, hi_b = np.percentile(boot, [2.5, 97.5], axis=0)
        band_label = f"95% CI ({n} seeds)"
    else:
        lo_b, hi_b = mean - sd, mean + sd
        band_label = f"\u00b11 std ({n} seeds)"
    x = grid / 1e6
    # slide version: wide, large fonts, thicker lines, no legend
    fs = dict(base=15, tick=13, note=12) if slide else dict(base=9, tick=8, note=6.5)
    plt.rcParams.update({"font.size": fs["base"], "axes.labelsize": fs["base"],
                         "xtick.labelsize": fs["tick"], "ytick.labelsize": fs["tick"]})
    fig, ax = plt.subplots(figsize=(8.0, 4.2) if slide else (5.0, 3.0))
    if slide:
        out = out.replace(".pdf", "_slide.pdf")
    if show_seeds:
        for y in Y:
            ax.plot(x, y, lw=1.0 if slide else 0.6, alpha=0.2, color=RL_RED)
    ax.fill_between(x, lo_b, hi_b, color=RL_RED, alpha=0.18, lw=0,
                    label="RL, " + band_label)
    if best:
        line_label = f"RL, mean best-so-far ({n} seeds)"
    elif smooth > 1:
        line_label = f"RL, mean of {n} seeds (moving avg. {smooth} evals)"
    else:
        line_label = f"RL, mean of {n} seeds"
    ax.plot(x, mean, lw=3.0 if slide else 1.8, color=RL_RED, label=line_label)

    eval_mode = tag.startswith("eval")
    if eval_mode:   # baselines are validation costs; not comparable to reward
        for name, obj in VAL_BASELINES.items():
            ax.axhline(obj, ls=":", lw=2.0 if slide else 1.1, color=COLORS[name])
            ax.text(x[-1], obj, f"{name} (val.) ", fontsize=fs["note"],
                    color=COLORS[name], va="bottom", ha="right")
    if not eval_mode:
        ax.set_ylabel("Mean training episode reward (higher is better)")
    else:
        if slide:
            ax.set_ylabel("Best validation cost so far" if best
                          else "Validation cost")
        else:
            ax.set_ylabel("Best validation cost so far (lower is better)" if best
                          else "Held-out mean objective (lower is better)")
    ax.set_xlabel("Training steps (millions)")
    if slide:
        h, l = ax.get_legend_handles_labels()
        short = {line_label: ("Mean best-so-far, 8 seeds" if best else "Mean, 8 seeds"),
                 "RL, " + band_label: ("95% CI" if ci else "\u00b11 std")}
        ax.legend(h[::-1], [short.get(t, t) for t in l][::-1], frameon=False,
                  fontsize=fs["tick"], loc="upper right")
    else:
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(f"figures/{out}")
    fig.savefig(f"figures/{out[:-4]}.png", dpi=400)   # for the slide
    print(f"figures/{out}")

    # numbers to check the slide claim against
    if not eval_mode:
        print(f"final mean reward {mean[-1]:.1f}")
        return
    for name, obj in VAL_BASELINES.items():
        below = [int(grid[np.argmax(y < obj)]) if (y < obj).any() else None
                 for y in Y]
        print(f"first eval below {name}: per seed {below}")
    if best:
        for name, obj in VAL_BASELINES.items():
            k = np.argmax(mean < obj) if (mean < obj).any() else None
            print(f"mean best-so-far first below {name}: "
                  f"{int(grid[k]) if k is not None else None} steps")
    for name, obj in VAL_BASELINES.items():
        above = np.where(hi_b >= obj)[0]          # evals where band touches the line
        if len(above) == 0:
            stays = int(grid[0])
        elif above[-1] + 1 < len(grid):
            stays = int(grid[above[-1] + 1])
        else:
            stays = None
        print(f"whole band stays below {name} from: {stays} steps")
    print(f"final mean {mean[-1]:.1f} \u00b1 {sd[-1]:.1f}; "
          f"min of mean {mean.min():.1f} at {int(grid[mean.argmin()])} steps")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("curves")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--labels", nargs="+", required=True)
    c.add_argument("--tag", default="rollout/ep_rew_mean")

    cm = sub.add_parser("curves_mean")
    cm.add_argument("--runs", nargs="+", required=True)
    cm.add_argument("--tag", default="eval/heldout_obj")
    cm.add_argument("--no-seeds", action="store_true")
    cm.add_argument("--smooth", type=int, default=1,
                    help="trailing moving average over N evaluations")
    cm.add_argument("--ci", action="store_true",
                    help="95%% bootstrap CI band instead of +-1 std")
    cm.add_argument("--slide", action="store_true",
                    help="large fonts, wide, no legend (for slides)")
    cm.add_argument("--best", action="store_true",
                    help="plot the best-so-far (kept checkpoint) per seed")

    r = sub.add_parser("results")
    r.add_argument("--csv", required=True)

    w = sub.add_parser("weather")
    w.add_argument("--clear", required=True)
    w.add_argument("--stochastic", required=True)
    w.add_argument("--labels", nargs=2,
                   default=["Deterministic", "Stochastic weather"])
    w.add_argument("--out", default="fig_weather.pdf")
    w.add_argument("--scatter", action="store_true")

    args = ap.parse_args()
    if args.cmd == "curves":
        fig_curves(args.runs, args.labels, args.tag)
    elif args.cmd == "curves_mean":
        fig_curves_mean(args.runs, args.tag, show_seeds=not args.no_seeds,
                        best=args.best, smooth=args.smooth, ci=args.ci,
                        slide=args.slide)
    elif args.cmd == "results":
        df = pd.read_csv(args.csv)
        fig_decomposition(df)
        fig_latency(df)
        fig_scatter(df)
    elif args.cmd == "weather":
        df_a, df_b = pd.read_csv(args.clear), pd.read_csv(args.stochastic)
        fig_weather(df_a, df_b, labels=tuple(args.labels), out=args.out)
        if args.scatter:
            fig_weather_scatter(df_a, df_b)