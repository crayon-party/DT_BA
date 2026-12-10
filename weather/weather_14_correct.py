"""Correct the ERA5 series toward the buoys: quantile mapping per variable and season.

What it does
    For each variable (wind, gust, Hs) and season (DJF, MAM, JJA, SON) it compares the ERA5
    values with the buoy values over the same hours, and builds a map: "an ERA5 value at this
    percentile becomes the buoy value at the same percentile". Order of events is not changed,
    only the strength of each value. Maps from several stations are averaged with equal weight.
    Above the highest mapped percentile the shift of the top value is kept (slope 1); below the
    lowest, values are scaled. Gust is never allowed below wind.

Two ways of checking it on data it was NOT fitted on
    loso   leave one station out: fit on the other stations, test on the held-out one
    split  fit on all stations up to --fit-end, test on --test-start onward

And a final fit on everything
    fit    writes the corrected series and the map table (the map table is the portable "model")

Run from the weather folder (nothing is run until you do it):
    python weather_14_correct.py                   # validate (loso + split) and fit
    python weather_14_correct.py --mode loso
    python weather_14_correct.py --mode fit
    python weather_14_correct.py --stn 22104,22189 # other stations; --csv other series

Reads   weather_busan.csv (wind, gust, hs) and data/kma_api/<stn>_*.csv
Writes  results/correction_validation.csv, results/correction_table.csv,
        results/weather_busan_corrected.csv (fit mode)
Buoy wind is used as measured (--height-factor 1.0). A 4 m to 10 m factor is not verified.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import weather_config as cfg
import weather_tools as wt

HERE = Path(__file__).parent

ap = argparse.ArgumentParser(description="Quantile-mapping correction of ERA5 toward buoys")
ap.add_argument("--csv", default="weather_busan.csv")
ap.add_argument("--stn", default="22104,22189,22188", help="comma-separated buoy stations")
ap.add_argument("--mode", default="both", choices=["loso", "split", "fit", "both"],
                help="both = loso + split + fit")
ap.add_argument("--fit-end", type=int, default=2021, help="last year used for fitting (split mode)")
ap.add_argument("--test-start", type=int, default=2022, help="first test year (split mode)")
ap.add_argument("--height-factor", type=float, default=1.0)
ap.add_argument("--merge-gap", type=int, default=2)
ap.add_argument("--min-len", type=int, default=2)
ap.add_argument("--min-n", type=int, default=500, help="minimum hours per station, variable, season")
ap.add_argument("--out", default="results")
ap.add_argument("--data", default="data")
args = ap.parse_args()

STNS = [s.strip() for s in args.stn.split(",")]
OUT = HERE / args.out
OUT.mkdir(exist_ok=True)

SEASONS = ["DJF", "MAM", "JJA", "SON"]
SEAS = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])      # month 1..12 -> season (index 0 unused)
VARS = {"wind": ("w", "e_w"), "gust": ("g", "e_g"), "hs": ("hs", "e_hs")}
P = np.unique(np.r_[0.001, 0.005, np.arange(0.01, 1.0, 0.01), 0.995, 0.999])

# --- data ---------------------------------------------------------------------------------
era = pd.read_csv(HERE / args.csv, index_col=0, parse_dates=True)[["wind", "gust", "hs"]]
era_e = era.rename(columns={"wind": "e_w", "gust": "e_g", "hs": "e_hs"})
DATA = {}
for stn in STNS:
    buoy = wt.load_buoy(stn, HERE / args.data, args.height_factor)
    DATA[stn] = buoy.join(era_e, how="inner")
    d = DATA[stn]
    print(f"Station {stn}: {len(d)} hours, {d.index.min():%Y-%m-%d} to {d.index.max():%Y-%m-%d}")


# --- the correction -----------------------------------------------------------------------
def fit_maps(data):
    """data: {station: DataFrame}. Returns {(var, season): (era5 quantiles, buoy quantiles)}."""
    maps = {}
    for var, (b, e) in VARS.items():
        for s in range(4):
            qs = []
            for d in data.values():
                x = d[[b, e]].dropna()
                x = x[SEAS[x.index.month] == s]
                if len(x) >= args.min_n:
                    qs.append((np.quantile(x[e], P), np.quantile(x[b], P)))
            if qs:
                qe = np.mean([q[0] for q in qs], axis=0)
                qb = np.mean([q[1] for q in qs], axis=0)
                qe = np.maximum.accumulate(qe) + 1e-9 * np.arange(len(P))   # strictly increasing
                qb = np.maximum.accumulate(qb)
                maps[(var, s)] = (qe, qb)
    return maps


def map_values(x, qe, qb):
    y = np.interp(x, qe, qb)
    hi = x > qe[-1]
    y[hi] = qb[-1] + (x[hi] - qe[-1])
    lo = x < qe[0]
    if qe[0] > 0:
        y[lo] = x[lo] * qb[0] / qe[0]
    return np.maximum(y, 0)


def correct(frame, maps):
    """frame has e_w, e_g, e_hs. Returns DataFrame with c_w, c_g, c_hs on the same index."""
    out = pd.DataFrame(index=frame.index)
    seas = SEAS[frame.index.month]
    for var, (_, e) in VARS.items():
        c = frame[e].astype(float).copy()
        for s in range(4):
            if (var, s) in maps:
                m = (seas == s) & c.notna().values
                if m.any():
                    c[m] = map_values(c[m].values, *maps[(var, s)])
        out["c_" + e[2:]] = c
    out["c_g"] = np.maximum(out["c_g"], out["c_w"])
    return out


# --- scoring ------------------------------------------------------------------------------
def score(ev):
    """ev: DataFrame with w,g,hs (buoy), e_*, c_*. Returns a list of (metric, buoy, raw, corrected)."""
    rows = []
    m = ev[["w", "g", "e_w", "e_g", "c_w", "c_g"]].dropna()
    n = len(m)
    if n < 1000:
        return rows
    for th in cfg.WIND:
        rows.append((f"wind >= {th:g} kt (% hours)", *[100 * (m[c] >= th).mean() for c in ("w", "e_w", "c_w")]))
    for th in cfg.GUST:
        if np.isfinite(th):
            rows.append((f"gust >= {th:g} kt (% hours)", *[100 * (m[c] >= th).mean() for c in ("g", "e_g", "c_g")]))
    mh = ev[["hs", "e_hs", "c_hs"]].dropna()
    if len(mh) >= 1000:
        for th in (1.5, 2.0, 2.5, 3.0):
            rows.append((f"Hs >= {th:g} m (% hours)", *[100 * (mh[c] >= th).mean() for c in ("hs", "e_hs", "c_hs")]))
    zero = np.zeros(n)
    lv = {"buoy": cfg.to_level(m.w.values, m.g.values, zero),
          "raw": cfg.to_level(m.e_w.values, m.e_g.values, zero),
          "corr": cfg.to_level(m.c_w.values, m.c_g.values, zero)}
    seg = wt.segments(m.index)
    for k in (1, 2, 3):
        rows.append((f"level >= {k} (% hours)", *[100 * (lv[s] >= k).mean() for s in ("buoy", "raw", "corr")]))
    for k in (1, 2, 3):
        st = []
        for s in ("buoy", "raw", "corr"):
            runs = wt.spell_runs(wt.debounce(lv[s] >= k, seg, args.merge_gap, args.min_len), seg)
            st.append((len(runs), np.mean([j - i + 1 for i, j in runs]) if runs else np.nan))
        rows.append((f"level >= {k} spells per 1000 h", *[1000 * x[0] / n for x in st]))
        rows.append((f"level >= {k} mean spell (h)", *[x[1] for x in st]))
    return rows


def report(title, ev, tag, store):
    rows = score(ev)
    print(f"\n=== {title} ===")
    if not rows:
        print("  too few hours")
        return
    print(f"{'metric':32s} {'buoy':>8s} {'ERA5':>8s} {'corrected':>10s} {'ERA5/buoy':>10s} {'corr/buoy':>10s}")
    for name, b, r, c in rows:
        rr = r / b if b else np.nan
        cc = c / b if b else np.nan
        print(f"{name:32s} {b:8.2f} {r:8.2f} {c:10.2f} {rr:10.2f} {cc:10.2f}")
        store.append(dict(check=tag, metric=name, buoy=b, era5=r, corrected=c, era5_over_buoy=rr, corr_over_buoy=cc))


results = []
print(f"\nSeasons: {SEASONS}. Spell rule: merge gaps <= {args.merge_gap} h, drop < {args.min_len} h.")

# --- leave one station out ----------------------------------------------------------------
if args.mode in ("loso", "both"):
    if len(STNS) < 2:
        print("loso needs at least two stations")
    for held in STNS if len(STNS) > 1 else []:
        others = {s: DATA[s] for s in STNS if s != held}
        maps = fit_maps(others)
        d = DATA[held]
        ev = d.join(correct(d[["e_w", "e_g", "e_hs"]], maps))
        report(f"LEAVE-ONE-STATION-OUT: test {held}, fitted on {', '.join(others)}", ev,
               f"loso_{held}", results)

# --- split by years -----------------------------------------------------------------------
if args.mode in ("split", "both"):
    fit_data = {s: d[d.index.year <= args.fit_end] for s, d in DATA.items()}
    maps = fit_maps(fit_data)
    for s, d in DATA.items():
        t = d[d.index.year >= args.test_start]
        if len(t) < 1000:
            continue
        ev = t.join(correct(t[["e_w", "e_g", "e_hs"]], maps))
        report(f"SPLIT YEARS: test {s} {args.test_start}+, fitted on years <= {args.fit_end}", ev,
               f"split_{s}", results)

if results:
    pd.DataFrame(results).to_csv(OUT / "correction_validation.csv", index=False)
    print(f"\nSaved {args.out}/correction_validation.csv")

# --- final fit on everything --------------------------------------------------------------
if args.mode in ("fit", "both"):
    maps = fit_maps(DATA)
    table = [dict(var=v, season=SEASONS[s], prob=p, era5=a, buoy=b)
             for (v, s), (qe, qb) in maps.items() for p, a, b in zip(P, qe, qb)]
    pd.DataFrame(table).to_csv(OUT / "correction_table.csv", index=False)
    corr = correct(era_e, maps)
    corr = corr.rename(columns={"c_w": "wind", "c_g": "gust", "c_hs": "hs"})[["wind", "gust", "hs"]]
    name = Path(args.csv).stem + "_corrected.csv"
    corr.to_csv(OUT / name)
    print(f"\nFinal fit on all stations and years ({len(maps)} maps).")
    print(f"Saved {args.out}/correction_table.csv (the portable map) and {args.out}/{name}")
    print("Mean of series: ERA5 -> corrected")
    for v in ("wind", "gust", "hs"):
        print(f"  {v:5s} {era[v].mean():7.3f} -> {corr[v].mean():7.3f}")
