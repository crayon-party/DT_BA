"""Validation of the weather model: generator checks and buoy checks in one script.

Three modes (generator and buoy replace weather_11_buoy_check.py, weather_12_spell_check.py, weather_13_buoy_spells.py):

  generator   Does the block bootstrap reproduce how LONG each weather level lasts, not only how
              often it occurs? Compares train real / bootstrap / valid real / test real: spells per
              year, mean / median / p90 / p99 / max duration, share of hours, a two-sample KS
              distance (descriptive, not a p-value), and a small-sample check that places the real
              value inside the spread of equally long bootstrap chunks.
              Writes results/spell_check<tag>.csv  (and plots with --plot).

  interannual Does the bootstrap keep the spread BETWEEN years (some years much rougher than others) and the link
              between neighbouring weeks? Compares the real record with synthetic years for the whole year and for
              each season, at levels 2 and 3, for several block lengths (--block-days 7,14,28). Rank near 1: the real
              years are more spread out than the synthetic ones.
              Writes results/interannual<tag>.csv.

  buoy        Buoy vs ERA5 on the same hours, per station.
              stats : wind / gust / Hs statistics, hours per year above each threshold, results by
                      period and season, daily cycle, weather levels.
              spells: spell lengths of buoy and ERA5 on the same valid hours, with the optional hold
                      rule (--merge-gap, --min-len, applied to both series) and the timing overlap.
              Writes results/buoy_spells_<stn><tag>.csv  (spells part).

A spell is an unbroken run of hours at or above a level. Levels come from weather_config.py
(to_level), wave limits included (Hs 1.5 / 2.0 / 3.0 m); --hs replaces the wave limits for this run only.

Site: with --site A the hourly series, the year splits, the buoys and the results folder come from
sites.json (see weather_sites.py). Without --site the old defaults apply (weather_busan.csv,
2000-2017 / 2018-2021 / 2022-2025, buoy 22104, folder results/).

Run from the weather folder:
    python weather_validate.py generator
    python weather_validate.py generator --hs 1.5,2.0,3.0 --plot --tag waves
    python weather_validate.py interannual --site A --tag waves
    python weather_validate.py buoy --stn 22104
    python weather_validate.py buoy --stn 22104 --only spells --merge-gap 2 --min-len 2 --tag deb
    python weather_validate.py buoy --site B                   # every buoy assigned to site B
    python weather_validate.py buoy --stn 22104 > results/buoy_check_22104.txt   # keep the printout

    python weather_validate.py buoy --site C --only extras      # the other ERA5 variables against the buoy
                                                                # (pressure, air and sea temperature, wave period
                                                                # and direction). Validation only: nothing is adjusted.

Reads the hourly series (columns wind, gust, hs; kt, kt, m) and data/kma_api/<stn>_<year>.csv
(from weather_10_kma_buoy.py). Buoy quality control is weather_tools.load_buoy.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import weather_config as cfg
import weather_tools as wt

HERE = Path(__file__).parent
HEIGHT_FACTOR = 1.10    # buoy wind sensor (3.6-4.4 m at all KMA stations in the station list) to 10 m; range 1.08-1.12.
                        # Default of --height-factor in the spell part; shown beside the raw buoy in the stats part


def P(x):
    p = Path(x)
    return p if p.is_absolute() else HERE / p


def years_of(s):
    a, b = str(s).split("-")
    return int(a), int(b)


# =============================================================================================
# generator mode
# =============================================================================================
def to_years(d, y0, y1):
    """Shape (years, 8760, 3); Feb 29 dropped. Identical to weather_04_sets.py."""
    d = d[str(y0):str(y1)]
    d = d[~((d.index.month == 2) & (d.index.day == 29))]
    return d.values.reshape(y1 - y0 + 1, 8760, 3)


def block_bootstrap(arr, years, block_days, seed):
    """Identical to weather_04_sets.py."""
    rng = np.random.default_rng(seed)
    L = block_days * 24
    out = []
    for _ in range(years):
        for start in range(0, 8760, L):
            y = rng.integers(arr.shape[0])
            out.append(arr[y, start:start + L])
    return np.concatenate(out)          # shape (hours, 3)


def spell_lengths(flag):
    """Durations (hours) of unbroken runs of True."""
    a = np.asarray(flag, dtype=int)
    d = np.diff(np.r_[0, a, 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def pct(d, q):
    return float(np.percentile(d, q)) if len(d) else float("nan")


def run_generator(args, csv, splits, out):
    t0, t1 = splits["train"]
    v0, v1 = splits["valid"]
    s0, s1 = splits["test"]
    df = pd.read_csv(P(csv), index_col=0, parse_dates=True)[["wind", "gust", "hs"]]
    train_arr = to_years(df, t0, t1)
    valid_arr = to_years(df, v0, v1)
    test_arr = to_years(df, s0, s1)
    boot = block_bootstrap(train_arr, args.years, args.block_days, args.seed)

    def levels_of(a):
        a = a.reshape(-1, 3)
        return cfg.to_level(a[:, 0], a[:, 1], a[:, 2])

    SETS = {
        "train real": (levels_of(train_arr), train_arr.shape[0]),
        "bootstrap": (levels_of(boot), args.years),
        "valid real": (levels_of(valid_arr), valid_arr.shape[0]),
        "test real": (levels_of(test_arr), test_arr.shape[0]),
    }

    print("Levels in use (kt, kt, m; inf = criterion off):")
    print("  wind", cfg.WIND, " gust", cfg.GUST, " Hs", cfg.HS)
    print(f"Sets: train {t0}-{t1}, valid {v0}-{v1}, test {s0}-{s1}; bootstrap {args.years} years, "
          f"{args.block_days}-day blocks, seed {args.seed}")
    print("Note: spells that run across a block join in the bootstrap are cut or spliced; this "
          "check measures how much that matters.\n")

    rows, durations = [], {}
    for k in (1, 2, 3):
        print(f"=== level >= {k} ===")
        print(f"{'set':11s} {'years':>5s} {'spells':>7s} {'per yr':>7s} {'mean h':>7s} "
              f"{'median':>7s} {'p90':>6s} {'p99':>6s} {'max':>5s} {'% hours':>8s}")
        for name, (lv, ny) in SETS.items():
            d = spell_lengths(lv >= k)
            durations[(name, k)] = d
            rec = dict(set=name, level=k, years=ny, spells=len(d), spells_per_year=len(d) / ny,
                       mean_h=float(d.mean()) if len(d) else float("nan"), median_h=pct(d, 50),
                       p90_h=pct(d, 90), p99_h=pct(d, 99), max_h=int(d.max()) if len(d) else 0,
                       pct_hours=float((lv >= k).mean() * 100))
            rows.append(rec)
            print(f"{name:11s} {ny:5d} {rec['spells']:7d} {rec['spells_per_year']:7.1f} "
                  f"{rec['mean_h']:7.1f} {rec['median_h']:7.1f} {rec['p90_h']:6.1f} "
                  f"{rec['p99_h']:6.1f} {rec['max_h']:5d} {rec['pct_hours']:8.2f}")
        for name in ("train real", "valid real", "test real"):
            a, b = durations[("bootstrap", k)], durations[(name, k)]
            if len(a) and len(b):
                print(f"  KS distance, bootstrap vs {name}: {stats.ks_2samp(a, b).statistic:.3f}")
        print()

    print("=== real value inside the spread of equally long bootstrap chunks ===")
    print("(rank = share of chunks at or below the real value; 0.05-0.95 is a comfortable fit)")
    print(f"{'set':11s} {'level':>5s} {'stat':>11s} {'real':>7s} {'boot p5':>8s} "
          f"{'p50':>6s} {'p95':>6s} {'rank':>6s}")
    blv = SETS["bootstrap"][0]
    for name in ("train real", "valid real", "test real"):
        lv, ny = SETS[name]
        n_chunks = args.years // ny
        if n_chunks < 5:
            continue
        chunks = blv[:n_chunks * ny * 8760].reshape(n_chunks, ny * 8760)
        for k in (1, 2, 3):
            real_d = durations[(name, k)]
            real = {"spells/yr": len(real_d) / ny,
                    "mean h": float(real_d.mean()) if len(real_d) else float("nan")}
            boot_stat = {"spells/yr": [], "mean h": []}
            for c in chunks:
                d = spell_lengths(c >= k)
                boot_stat["spells/yr"].append(len(d) / ny)
                boot_stat["mean h"].append(d.mean() if len(d) else np.nan)
            for stat_name in ("spells/yr", "mean h"):
                x = np.array(boot_stat[stat_name], dtype=float)
                x = x[~np.isnan(x)]
                if len(x) and not np.isnan(real[stat_name]):
                    rank = float((x <= real[stat_name]).mean())
                    print(f"{name:11s} {k:5d} {stat_name:>11s} {real[stat_name]:7.2f} "
                          f"{np.percentile(x, 5):8.2f} {np.percentile(x, 50):6.2f} "
                          f"{np.percentile(x, 95):6.2f} {rank:6.2f}")

    suffix = f"_{args.tag}" if args.tag else ""
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"spell_check{suffix}.csv", index=False)
    print(f"\nSaved {out.name}/spell_check{suffix}.csv")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for k in (1, 2, 3):
            fig, ax = plt.subplots(figsize=(6, 4))
            for name in SETS:
                d = np.sort(durations[(name, k)])
                if len(d):
                    ax.step(d, 1 - np.arange(len(d)) / len(d), where="post", label=name)
            ax.set_yscale("log")
            ax.set_xlabel(f"spell duration at level >= {k} (hours)")
            ax.set_ylabel("share of spells lasting at least this long")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / f"spell_check{suffix}_level{k}.png", dpi=150)
            plt.close(fig)
        print(f"Saved plots in {out.name}/")


# =============================================================================================
# interannual mode
# =============================================================================================
SEASON_MONTHS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)     # the 8760-hour year (no 29 Feb)
WEEK_H = 7 * 24


def season_masks():
    """Boolean mask over the 8760 hours of a year for each season (DJF = Jan, Feb and Dec of the same year)."""
    month_of_hour = np.repeat(np.arange(1, 13), np.array(MONTH_DAYS) * 24)
    return {s: np.isin(month_of_hour, m) for s, m in SEASON_MONTHS.items()}


def hours_by_period(flag, masks):
    """Hours per year at or above a level, for the whole year and each season: dict name -> (years,)."""
    out = {"year": flag.sum(axis=1).astype(float)}
    for s, m in masks.items():
        out[s] = flag[:, m].sum(axis=1).astype(float)
    return out


def weekly_counts(flag):
    """Hours per week over the first 52 whole weeks of each year: shape (years, 52)."""
    n_w = flag.shape[1] // WEEK_H
    return flag[:, :n_w * WEEK_H].reshape(flag.shape[0], n_w, WEEK_H).sum(axis=2).astype(float)


def lag1_anomaly(wk):
    """Correlation of each week with the next one, after removing every week's mean over the years.
    wk has shape (..., years, weeks); one value per leading index."""
    an = wk - wk.mean(axis=-2, keepdims=True)
    a, b = an[..., :-1], an[..., 1:]
    num = (a * b).sum(axis=(-2, -1))
    den = np.sqrt((a * a).sum(axis=(-2, -1)) * (b * b).sum(axis=(-2, -1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


def run_interannual(args, csv, splits, out):
    """Does the bootstrap keep the spread between years and the link between neighbouring weeks?"""
    t0, t1 = splits["train"]
    s1 = splits["test"][1]
    df = pd.read_csv(P(csv), index_col=0, parse_dates=True)[["wind", "gust", "hs"]]
    train_arr = to_years(df, t0, t1)
    all_arr = to_years(df, t0, s1)

    def level_years(a):
        a = a.reshape(-1, 3)
        return cfg.to_level(a[:, 0], a[:, 1], a[:, 2]).reshape(-1, 8760)

    masks = season_masks()
    real, ref = level_years(train_arr), level_years(all_arr)
    ny = real.shape[0]
    blocks = [int(x) for x in str(args.block_days).split(",")]
    rng = np.random.default_rng(args.seed + 7)
    print("Levels in use (kt, kt, m; inf = criterion off):")
    print("  wind", cfg.WIND, " gust", cfg.GUST, " Hs", cfg.HS)
    print(f"Real record: {ny} training years ({t0}-{t1}); reference: all {all_arr.shape[0]} years ({t0}-{s1}). "
          f"Synthetic: {args.years} years from the training years, seed {args.seed}.")
    print("Spread = standard deviation (sd) of the hours per year at or above a level; seasons: DJF = Jan, Feb, Dec.")
    print(f"syn{ny}y = the sd seen in {args.subsets} random draws of {ny} synthetic years, i.e. what {ny} years of a "
          f"correct generator would show. rank = share of those draws at or below the real value: near 1 means the real "
          f"years are more spread out than the synthetic ones, near 0 less; 0.05-0.95 is a comfortable fit.\n")
    rows = []
    for bd in blocks:
        boot = block_bootstrap(train_arr, args.years, bd, args.seed)
        syn = level_years(boot.reshape(args.years, 8760, 3))
        del boot
        draw = rng.random((args.subsets, args.years)).argsort(axis=1)[:, :ny]    # random sets of ny synthetic years
        print("=" * 100)
        print(f"blocks of {bd} days")
        print("=" * 100)
        for k in (2, 3):
            real_p = hours_by_period(real >= k, masks)
            ref_p = hours_by_period(ref >= k, masks)
            syn_p = hours_by_period(syn >= k, masks)
            print(f"\nlevel >= {k}: hours per year")
            print(f"{'period':7s} {'real mean':>9s} {'syn mean':>9s} {'real sd':>8s} {'ref sd':>7s} {'syn sd':>7s} "
                  f"{'syn/real':>8s} {'syn' + str(ny) + 'y p5':>10s} {'p50':>6s} {'p95':>6s} {'rank':>6s}")
            for name in ("year", "DJF", "MAM", "JJA", "SON"):
                r, f, s = real_p[name], ref_p[name], syn_p[name]
                r_sd, f_sd, s_sd = r.std(ddof=1), f.std(ddof=1), s.std(ddof=1)
                sub_sd = s[draw].std(axis=1, ddof=1)
                p5, p50, p95 = np.percentile(sub_sd, [5, 50, 95])
                ratio = s_sd / r_sd if r_sd > 0 else float("nan")
                rank = float((sub_sd <= r_sd).mean()) if (r_sd > 0 or sub_sd.max() > 0) else float("nan")   # nan: no hours at all
                print(f"{name:7s} {r.mean():9.1f} {s.mean():9.1f} {r_sd:8.1f} {f_sd:7.1f} {s_sd:7.1f} "
                      f"{ratio:8.2f} {p5:10.1f} {p50:6.1f} {p95:6.1f} {rank:6.2f}")
                rows.append(dict(block_days=bd, level=k, period=name, stat="sd_hours_per_year", real=r_sd,
                                 reference=f_sd, synthetic=s_sd, p5=p5, p50=p50, p95=p95, ratio=ratio, rank=rank,
                                 real_mean=r.mean(), syn_mean=s.mean()))
            lr = float(lag1_anomaly(weekly_counts(real >= k)))
            lf = float(lag1_anomaly(weekly_counts(ref >= k)))
            wk_syn = weekly_counts(syn >= k)
            lsub = lag1_anomaly(wk_syn[draw])
            ls = float(lag1_anomaly(wk_syn))
            q5, q50, q95 = np.nanpercentile(lsub, [5, 50, 95])
            lrank = float(np.nanmean(lsub <= lr))
            print(f"week-to-week link (correlation of a week's hours with the next week's, seasonal cycle removed): "
                  f"real {lr:.2f}, reference {lf:.2f}, synthetic {ls:.2f}; syn{ny}y p5/p50/p95 "
                  f"{q5:.2f}/{q50:.2f}/{q95:.2f}; rank {lrank:.2f}")
            rows.append(dict(block_days=bd, level=k, period="all", stat="week_lag1_corr", real=lr, reference=lf,
                             synthetic=ls, p5=q5, p50=q50, p95=q95, ratio=float("nan"), rank=lrank,
                             real_mean=float("nan"), syn_mean=float("nan")))
        print()
    suffix = f"_{args.tag}" if args.tag else ""
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"interannual{suffix}.csv", index=False)
    print(f"Saved {out.name}/interannual{suffix}.csv")


# =============================================================================================
# buoy mode
# =============================================================================================
def buoy_stats(c, n_all):
    """Statistics part: buoy w, g, hs against ERA5 e_w, e_g, e_hs on common valid hours."""
    cw = c[["w", "e_w"]].dropna()
    cg = c[["g", "e_g"]].dropna()
    ch = c[["hs", "e_hs"]].dropna()
    print("Common valid hours: wind %d (%.1f%%), gust %d, Hs %d"
          % (len(cw), 100 * len(cw) / n_all, len(cg), len(ch)))

    def line(name, x, y):
        print(f"{name:5s} corr {np.corrcoef(x, y)[0, 1]:.2f} | mean buoy {x.mean():.2f} ERA5 {y.mean():.2f}"
              f" | p95 {x.quantile(.95):.1f}/{y.quantile(.95):.1f} p99 {x.quantile(.99):.1f}/{y.quantile(.99):.1f}"
              f" p99.9 {x.quantile(.999):.1f}/{y.quantile(.999):.1f} max {x.max():.1f}/{y.max():.1f}")

    print("\n=== Overall (buoy / ERA5) ===")
    line("wind", cw.w, cw.e_w)
    line("gust", cg.g, cg.e_g)
    line("Hs", ch.hs, ch.e_hs)

    print("\n=== Hours per year at or above each threshold (common valid hours, scaled to 8766 h/yr) ===")
    sc = 8766 / len(cw)
    for th in (19.4, 28, 34):
        nb, ne = (cw.w >= th).sum(), (cw.e_w >= th).sum()
        print(f" wind>={th}: buoy {nb*sc:7.0f}  buoy x{HEIGHT_FACTOR:.2f} {(cw.w*HEIGHT_FACTOR >= th).sum()*sc:7.0f}"
              f"  ERA5 {ne*sc:7.0f}   ERA5/buoy {ne/max(nb, 1):.2f}")
    for th in (35, 40):
        nb, ne = (cg.g >= th).sum(), (cg.e_g >= th).sum()
        print(f" gust>={th}: buoy {nb*8766/len(cg):7.0f}  ERA5 {ne*8766/len(cg):7.0f}   ERA5/buoy {ne/max(nb, 1):.2f}")
    for th in (1.5, 2.0, 2.5, 3.0):
        nb, ne = (ch.hs >= th).sum(), (ch.e_hs >= th).sum()
        print(f" Hs>={th}: buoy {nb*8766/len(ch):7.0f}  ERA5 {ne*8766/len(ch):7.0f}   ERA5/buoy {ne/max(nb, 1):.2f}")

    print("\n=== By period (mean wind kt buoy / ERA5; hours >= 19.4 kt) ===")
    for a, z in ((2000, 2005), (2006, 2011), (2012, 2017), (2018, 2025)):
        q = cw[(cw.index.year >= a) & (cw.index.year <= z)]
        nb, ne = (q.w >= 19.4).sum(), (q.e_w >= 19.4).sum()
        print(f" {a}-{z}: n={len(q):6d} mean {q.w.mean():.2f}/{q.e_w.mean():.2f}; "
              f">=19.4 kt hours buoy {nb} ERA5 {ne} -> ERA5/buoy {ne/max(nb, 1):.2f}")

    print("\n=== By season (mean wind kt; hours >= 19.4 kt buoy vs ERA5) ===")
    for name, ms in (("DJF", (12, 1, 2)), ("MAM", (3, 4, 5)), ("JJA", (6, 7, 8)), ("SON", (9, 10, 11))):
        q = cw[cw.index.month.isin(ms)]
        print(f" {name}: mean {q.w.mean():.1f}/{q.e_w.mean():.1f}; >=19.4: {(q.w >= 19.4).sum()} vs {(q.e_w >= 19.4).sum()}")

    print("\n=== Daily cycle (KST hour): mean wind kt, buoy then ERA5 ===")
    cw2 = cw.copy()
    cw2["h"] = (cw2.index + pd.Timedelta(hours=9)).hour
    dc = cw2.groupby("h")[["w", "e_w"]].mean()
    print(dc.round(2).T.to_string())
    print("Amplitude (max - min): buoy %.2f ERA5 %.2f" % (dc.w.max() - dc.w.min(), dc.e_w.max() - dc.e_w.min()))
    cg2 = cg.copy()
    cg2["h"] = (cg2.index + pd.Timedelta(hours=9)).hour
    dg = cg2.groupby("h")[["g", "e_g"]].mean()
    print("Gust daily amplitude: buoy %.2f ERA5 %.2f" % (dg.g.max() - dg.g.min(), dg.e_g.max() - dg.e_g.min()))
    print("Median gust/wind: ERA5 %.2f ; buoy %.2f"
          % ((cg.e_g / cw.reindex(cg.index).e_w).median(), (cg.g / cw.reindex(cg.index).w).median()))

    print("\n=== Weather levels on hours where wind AND gust are valid in both series ===")
    q = c[["w", "g", "e_w", "e_g"]].dropna()
    sc = 8766 / len(q)
    print("Hours:", len(q), f"({100*len(q)/n_all:.1f}% of all)")

    def levels(w_, g_):
        return (w_ >= 19.4), ((w_ >= 28) | (g_ >= 35)), ((w_ >= 34) | (g_ >= 40))

    for name, (w_, g_) in {"buoy": (q.w, q.g),
                           f"buoy x{HEIGHT_FACTOR:.2f} wind": (q.w * HEIGHT_FACTOR, q.g),
                           "ERA5": (q.e_w, q.e_g)}.items():
        L1, L2, L3 = levels(w_, g_)
        print(f" {name:18s} L1 {L1.sum()*sc:6.0f} h/yr  L2 {L2.sum()*sc:5.0f}  L3 {L3.sum()*sc:5.0f}")

    Lb, Le = levels(q.w, q.g), levels(q.e_w, q.e_g)
    for nm, a, bb in zip(("L1", "L2", "L3"), Lb, Le):
        both = (a & bb).sum()
        print(f" {nm}: buoy {a.sum()}, ERA5 {bb.sum()}, both {both} -> ERA5 catches "
              f"{both/max(a.sum(), 1):.0%} of buoy hours; {both/max(bb.sum(), 1):.0%} of ERA5 hours also at buoy")


def buoy_spells(c, stn, args, use_hs, out):
    """Spell part: buoy vs ERA5 spell lengths on the same valid hours."""
    need = ["w", "g", "e_w", "e_g"] + (["hs", "e_hs"] if use_hs else [])
    c = c.dropna(subset=need).copy()
    if not use_hs:
        c["hs"], c["e_hs"] = 0.0, 0.0
    print(f"Station {stn}: {len(c)} valid hours, {c.index.min():%Y-%m-%d} to {c.index.max():%Y-%m-%d}")
    print("Levels (kt, kt, m):", cfg.WIND, cfg.GUST, cfg.HS, "| waves", "ON" if use_hs else "off")
    print(f"Debounce: merge gaps <= {args.merge_gap} h, drop spells < {args.min_len} h "
          "(both applied to buoy and ERA5)")

    seg = wt.segments(c.index)
    lv_b = cfg.to_level(c.w.values, c.g.values, c.hs.values)
    lv_e = cfg.to_level(c.e_w.values, c.e_g.values, c.e_hs.values)

    def stat(sp):
        d = np.array([j - i + 1 for i, j in sp])
        if not len(d):
            return dict(n=0, mean=np.nan, median=np.nan, p90=np.nan, mx=0)
        return dict(n=len(d), mean=d.mean(), median=np.median(d), p90=np.percentile(d, 90), mx=int(d.max()))

    rows = []
    H = len(c)
    for k in (1, 2, 3):
        fb = wt.debounce(lv_b >= k, seg, args.merge_gap, args.min_len)
        fe = wt.debounce(lv_e >= k, seg, args.merge_gap, args.min_len)
        sb, se = wt.spell_runs(fb, seg), wt.spell_runs(fe, seg)
        sb_s, se_s = stat(sb), stat(se)

        def hit(a_list, ref):
            mask = np.zeros(H + 1, dtype=int)
            for i, j in ref:
                mask[max(0, i - args.tol):min(H, j + args.tol + 1)] += 1
            cs = np.cumsum(mask)
            return sum(1 for i, j in a_list if (cs[j] - (cs[i - 1] if i > 0 else 0)) > 0)

        hit_b = hit(sb, se)          # buoy spells that ERA5 also has
        hit_e = hit(se, sb)          # ERA5 spells that the buoy also has
        print(f"\n=== level >= {k} ===")
        print(f"{'':8s} {'spells':>7s} {'per 1000h':>10s} {'mean h':>7s} {'median':>7s} {'p90':>6s} "
              f"{'max':>5s} {'% hours':>8s}")
        for name, s_, lv in (("buoy", sb_s, fb), ("ERA5", se_s, fe)):
            print(f"{name:8s} {s_['n']:7d} {1000 * s_['n'] / H:10.2f} {s_['mean']:7.1f} {s_['median']:7.1f} "
                  f"{s_['p90']:6.1f} {s_['mx']:5d} {100 * lv.mean():8.2f}")
            rows.append(dict(station=stn, level=k, series=name, spells=s_['n'],
                             per_1000h=1000 * s_['n'] / H, mean_h=s_['mean'], median_h=s_['median'],
                             p90_h=s_['p90'], max_h=s_['mx'], pct_hours=100 * lv.mean()))
        if sb:
            print(f"Overlap (+-{args.tol} h): {hit_b}/{len(sb)} buoy spells have an ERA5 spell "
                  f"({100 * hit_b / len(sb):.0f}%); {hit_e}/{len(se)} ERA5 spells have a buoy spell "
                  f"({100 * hit_e / max(len(se), 1):.0f}%)")

    suffix = f"_{args.tag}" if args.tag else ""
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"buoy_spells_{stn}{suffix}.csv", index=False)
    print(f"\nSaved {out.name}/buoy_spells_{stn}{suffix}.csv")

def _pair_line(name, unit, b, e, width=26):
    """One line of the extras table for a pair of series (buoy b, ERA5 e) on the same hours."""
    d = pd.concat([b, e], axis=1, keys=["b", "e"]).dropna()
    if len(d) < 100:
        return f"  {name:{width}s} not enough common hours ({len(d)})"
    diff = d.e - d.b
    return (f"  {name:{width}s} n {len(d):7d} | corr {d.b.corr(d.e):5.2f} | mean buoy {d.b.mean():8.2f} "
            f"ERA5 {d.e.mean():8.2f} | bias {diff.mean():+7.2f} | RMSE {np.sqrt((diff ** 2).mean()):6.2f} {unit}")


def buoy_extras(stn, era, data_dir):
    """Other ERA5 variables against the buoy. Validation only; nothing is changed or fitted."""
    need = ["msl", "t2m", "sst", "mwp", "mwd"]
    miss = [c for c in need if c not in era.columns]
    if miss:
        print(f"The series file has no {miss}. Rebuild it with weather_05_series.py (without --core-only).")
        return
    x = wt.load_buoy_extra(stn, data_dir)
    c = x.join(era[["msl", "t2m", "sst", "mwp", "mwd", "e_hs"]], how="inner")["2000-01-01":"2025-12-31"]
    print(f"Station {stn}: {len(x)} hourly rows; common hours with the series: {len(c)}")
    print("\n=== ERA5 against buoy (hours where both have a value) ===")
    print(_pair_line("sea level pressure", "hPa", c.pa, c.msl))
    print(_pair_line("air temperature (2 m)", "degC", c.ta, c.t2m))
    print(_pair_line("sea surface temperature", "degC", c.tw, c.sst))
    print(_pair_line("wave period (mean vs buoy)", "s", c.wp, c.mwp))
    rough = c[c.e_hs >= 1.5]
    print(_pair_line("  same, ERA5 Hs >= 1.5 m", "s", rough.wp, rough.mwp))

    print("\nSea level pressure, low-pressure hours per year (typhoons and deep lows):")
    cc = c[["pa", "msl"]].dropna()
    yrs = len(cc) / 8766
    for th in (1000, 990, 980):
        print(f"  < {th} hPa: buoy {(cc.pa < th).sum() / yrs:7.1f} h/yr  ERA5 {(cc.msl < th).sum() / yrs:7.1f} h/yr")
    print(f"  lowest value: buoy {cc.pa.min():.1f}  ERA5 {cc.msl.min():.1f} hPa")

    print("\nBias by season (ERA5 minus buoy): air temperature, sea temperature, pressure")
    seas = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
            9: "SON", 10: "SON", 11: "SON"}
    sname = pd.Series(c.index.month, index=c.index).map(seas)
    for s in ("DJF", "MAM", "JJA", "SON"):
        m = sname == s
        print(f"  {s}: air {np.nanmean((c.t2m - c.ta)[m]):+5.2f}  sea {np.nanmean((c.sst - c.tw)[m]):+5.2f}  "
              f"pressure {np.nanmean((c.msl - c.pa)[m]):+5.2f}")

    # wave direction is circular: difference wrapped to -180..180, hours with some waves only
    d = c[["wo", "mwd", "e_hs"]].dropna()
    d = d[d.e_hs >= 0.5]
    if len(d) >= 100:
        dd = ((d.mwd - d.wo + 180) % 360) - 180
        print(f"\nWave direction (circular; hours with ERA5 Hs >= 0.5 m, n {len(d)}): "
              f"median |difference| {dd.abs().median():.0f} deg; within 45 deg {100 * (dd.abs() <= 45).mean():.0f}%; "
              f"within 90 deg {100 * (dd.abs() <= 90).mean():.0f}%")
        print("  (assumes both give the direction the waves come from; the buoy definition is not checked)")

    r = (x.wh_max / x.wh_sig).where(x.wh_sig >= 0.5).dropna()
    if len(r):
        print(f"\nBuoy only: highest single wave / significant height (Hs >= 0.5 m, n {len(r)}): "
              f"median {r.median():.2f}, 5th {r.quantile(.05):.2f}, 95th {r.quantile(.95):.2f}")


def run_buoy(args, csv, stns, out):
    use_hs = args.hs is not None
    era = pd.read_csv(P(csv), index_col=0, parse_dates=True)
    era = era.rename(columns={"wind": "e_w", "gust": "e_g", "hs": "e_hs"})
    if args.only == "extras":
        for stn in stns:
            print("=" * 100)
            try:
                buoy_extras(stn, era, HERE / "data")
            except SystemExit as e:
                print(e)
        return
    n_all = len(era["2000-01-01":"2025-12-31"])
    for stn in stns:
        print("=" * 100)
        try:
            b = wt.load_buoy(stn, HERE / "data")        # raw buoy, factor applied below
        except SystemExit as e:
            print(e)
            continue
        print(f"Station {stn}: {len(b)} hourly rows; ERA5 hours 2000-2025: {n_all}")
        if args.only in ("both", "stats"):
            c = b.join(era[["e_w", "e_g", "e_hs"]], how="inner")["2000-01-01":"2025-12-31"]
            buoy_stats(c, n_all)
        if args.only in ("both", "spells"):
            if args.only == "both":
                print("\n" + "-" * 100 + "\nSpell lengths\n")
            b2 = b.copy()
            b2["w"], b2["g"] = b.w * args.height_factor, b.g * args.height_factor
            c = b2.join(era[["e_w", "e_g", "e_hs"]], how="inner")
            buoy_spells(c, stn, args, use_hs, out)


# =============================================================================================
def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--site", default=None, help="site label in sites.json (A, B, ...)")
    common.add_argument("--csv", default=None, help="hourly weather file (wind, gust, hs); default weather_busan.csv or the site's")
    common.add_argument("--train", default=None, help="years the generator draws from (default 2000-2017 or the site's)")
    common.add_argument("--valid", default=None, help="held-out years (default 2018-2021)")
    common.add_argument("--test", default=None, help="held-out years (default 2022-2025)")
    common.add_argument("--hs", default=None, help="wave thresholds for levels 1,2,3 (m), e.g. 1.5,2.0,3.0 (this run only)")
    common.add_argument("--out", default=None, help="output folder (default results, or the site's results folder)")
    common.add_argument("--tag", default="", help="suffix for the output files")

    ap = argparse.ArgumentParser(description="Validation of the weather model")
    sub = ap.add_subparsers(dest="mode", required=True)

    g = sub.add_parser("generator", parents=[common], help="spell-length check of the block bootstrap")
    g.add_argument("--block-days", type=int, default=7, help="bootstrap block length in days")
    g.add_argument("--years", type=int, default=500, help="synthetic years to generate")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--plot", action="store_true", help="save a duration plot per level")

    i = sub.add_parser("interannual", parents=[common], help="spread between years and week-to-week link of the block bootstrap")
    i.add_argument("--block-days", default="7,14,28", help="comma-separated bootstrap block lengths in days")
    i.add_argument("--years", type=int, default=500, help="synthetic years to generate")
    i.add_argument("--seed", type=int, default=42)
    i.add_argument("--subsets", type=int, default=2000, help="random draws of as many synthetic years as the record has")

    b = sub.add_parser("buoy", parents=[common], help="buoy vs ERA5")
    b.add_argument("--stn", default=None, help="comma-separated buoy stations (default: the site's buoys, else 22104)")
    b.add_argument("--only", choices=("both", "stats", "spells", "extras"), default="both")
    b.add_argument("--tol", type=int, default=3, help="hours of timing tolerance for the overlap")
    b.add_argument("--height-factor", type=float, default=HEIGHT_FACTOR,
                   help="multiply buoy wind and gust by this in the spell part (sensor height to 10 m; 1.0 = raw buoy)")
    b.add_argument("--merge-gap", type=int, default=0,
                   help="join two spells separated by at most this many hours (buoy AND ERA5)")
    b.add_argument("--min-len", type=int, default=1,
                   help="drop spells shorter than this many hours (buoy AND ERA5)")
    args = ap.parse_args()

    if args.hs:
        cfg.HS = [float(x) for x in args.hs.split(",")]     # to_level reads cfg.HS at call time

    site = None
    if args.site:
        import weather_sites as ws
        site = ws.load_site(args.site)
    csv = args.csv or (site.series_csv if site else "weather_busan.csv")
    splits = {"train": years_of(args.train) if args.train else (site.train if site else (2000, 2017)),
              "valid": years_of(args.valid) if args.valid else (site.valid if site else (2018, 2021)),
              "test": years_of(args.test) if args.test else (site.test if site else (2022, 2025))}
    out = P(args.out) if args.out else (site.results_dir if site else HERE / "results")

    if args.mode == "generator":
        run_generator(args, csv, splits, out)
    elif args.mode == "interannual":
        run_interannual(args, csv, splits, out)
    else:
        if args.stn:
            stns = [s.strip() for s in args.stn.split(",")]
        else:
            stns = site.buoy_ids if site else ["22104"]
        run_buoy(args, csv, stns, out)


if __name__ == "__main__":
    main()
