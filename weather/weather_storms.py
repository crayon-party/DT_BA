"""Storm insertion for the weather model: typhoons put into the synthetic years on purpose.

Why: a block bootstrap only recombines the weather that was observed, so it cannot give more or stronger
typhoons than the record, and none that took another track. This script separates the two parts and lets you
set each one.

  background   the 7-day block bootstrap (same blocks, seed logic and 8760-hour years as weather_04_sets.py /
               weather_validate.py). By default (--background masked) only blocks with NO storm hours are drawn,
               so the ERA5 hours around the real typhoons are not drawn a second time. --background asis keeps
               them (the plain bootstrap).
  storms       typhoons from IBTrACS whose centre came within --select km of the site point in the training
               years (the pool). Each synthetic year gets N storms (Poisson at the observed rate, or a fixed
               number), each at its original calendar date, +-window hours around the closest approach.
  response     The absolute gust and Hs come from the REAL storm: its ERA5 window at the site (wind, gust, Hs).
               The modelled storm (Holland field of weather_typhoon.py, the field checked against the buoys)
               only supplies the CHANGE: the modelled wind of the scenario minus the modelled wind of the real
               storm, hour by hour. Then
                   wind' = ERA5 wind + change
                   gust' = gust + gust factor x change   (that hour's gust / wind, at most the 95th percentile of
                                                          ERA5 gust / wind at winds of 30 kt or more in the pool)
                   Hs'   = Hs x (wind' / wind)^exponent  (both winds at least 15 kt; Hs capped just above the largest
                                                          Hs seen in the pool)
               At intensity 1.0 with no track shift and radius scale 1 the change is zero and the inserted window
               IS the real ERA5 window, so that set matches the record by construction. (A fit of Hs and gust to
               the modelled wind failed: ERA5 gust and Hs in a storm follow the whole storm, not the modelled wind
               at the site in that hour. See the notes of 16 Dec.)
  knobs        --intensity (modelled wind x k), --rate-scale / --n-storms (how many storms), --rmax-scale (storm
               radius), --shift-km / --shift-sd-km (storm tracks moved, fixed or at random: storms that did not
               happen here), --date-jitter-days, --storms (name storms on purpose), --select (how far away a
               storm may have passed and still be in the pool), --hs-exponent. The operating limits
               (weather_config.py) are NOT options.

    python weather_storms.py --site A --pool-only          # storm pool and storm-level comparison only
    python weather_storms.py --site A                      # observed rate, intensity 1.0 / 1.1 / 1.2
    python weather_storms.py --site A --rate-scale 2 --intensity 1.0,1.3
    python weather_storms.py --site A --n-storms 3         # exactly 3 storms in every year
    python weather_storms.py --site A --shift-sd-km 50     # every storm's track moved by a random 50 km (sd) each way
    python weather_storms.py --site A --shift-km 0,-60     # all tracks 60 km further south
    python weather_storms.py --site A --storms MAYSAK:2020 --n-storms 1 --intensity 1.0,1.2 --tag maysak
    python weather_storms.py --site A --background asis --rate-scale 0     # = the plain bootstrap
    python weather_storms.py --site A --hs-exponent 1.0    # sensitivity of the wave growth

Writes (data/<S>_long/):   storm_scenario<tag>_x<intensity>.npy   shape (years*8760, 3) = wind kt, gust kt, Hs m
                           storm_log<tag>.csv                     which storm went into which year, when, shifted by how much
                           storm_background<tag>.npy              with --save-background
          (results folder): storm_pool<tag>.csv, storm_check<tag>.txt
Nothing in the existing files is changed.

Limits to keep in mind (also for the paper):
  - The Hs growth exponent (default 1.5, between fetch-limited and fully developed seas) is an assumption, not a
    fit. Gust is assumed to grow with the wind at the gust factor ERA5 has in storms.
  - A track moved onto the eyewall gives the sharp Holland peak (up to Vmax), far above ERA5's hourly grid-cell
    winds. The radius of maximum wind is uncertain (IBTrACS), so the largest extremes of a shifted set depend on it.
  - Large changes (a storm moved from far away to close by) go beyond what the real window can tell: its waves
    and gust factor belong to the storm as it was. Moves of tens of km are the safe range.
  - Storms come only from the training years; --storms can name any storm of 2000-2025 on purpose.
  - A storm window replaces the background hours (it already contains its own real background weather).
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import weather_config as cfg
import weather_typhoon as wty

HERE = Path(__file__).parent
HOURS = 8760                 # a year without Feb 29
BLOCK_H = 7 * 24             # block length of the bootstrap
MIN_WIND_KT = 15.0           # floor under the wind ratio for Hs (storm waves start at about this wind), Assumed
GUST_REF_KT = 30.0           # gust factor cap: ERA5 gust / wind in pool hours at or above this wind
GUST_REF_PCT = 95            # ... at this percentile, Assumed
HS_CAP_FACTOR = 1.25         # Hs cap = this x the largest Hs in the pool windows (never below the real value), Assumed
EXCEED_TOL = (0.05, 0.05, 0.005)   # wind kt, gust kt, Hs m: half the printed resolution, so float32 rounding of a replayed record is not "above" it


@dataclass
class StormConfig:
    years: int = 500
    seed: int = 42
    background: str = "masked"          # masked | asis
    min_eligible: int = 5               # storm-free years a block position needs (else the least affected years)
    select_km: float = 370.0            # storm pool: centre within this distance of the site point (200 NM)
    window_h: int = 48                  # hours either side of the closest approach
    rate_scale: float = 1.0             # x the observed storms per year
    n_storms: Optional[int] = None      # fixed number per year (overrides the rate)
    storms: Optional[str] = None        # NAME:YEAR,NAME:YEAR  explicit pool (default: all training-year storms)
    date_jitter_days: int = 0           # shift each storm in time by up to +- this many days
    intensity: tuple = (1.0, 1.1, 1.2)  # modelled storm wind multipliers, one scenario set each
    rmax_scale: float = 1.0             # storm radius scale (0.56 / 1.0 / 1.83 = 10th / 90th percentile)
    shift_km: tuple = (0.0, 0.0)        # all storm tracks moved (east, north) km
    shift_sd_km: float = 0.0            # plus a random move of each storm (sd in km, each direction)
    hs_exponent: float = 1.5            # Hs' = Hs x (wind'/wind)^this, Assumed
    tag: str = ""


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def noleap_hour(ts):
    """Hour of the year on the 8760-hour grid (Feb 29 dropped; a Feb 29 hour maps to Feb 28)."""
    doy = ts.dayofyear - 1
    if ts.is_leap_year and ts.month >= 2 and (ts.month > 2 or ts.day == 29):
        doy -= 1
    return int(doy * 24 + ts.hour)


def to_years(d, y0, y1):
    """Shape (years, 8760, columns); Feb 29 dropped. Same as weather_validate.py."""
    d = d[str(y0):str(y1)]
    d = d[~((d.index.month == 2) & (d.index.day == 29))]
    return d.values.reshape(y1 - y0 + 1, HOURS, -1)


def spell_lengths(flag):
    a = np.asarray(flag, dtype=int)
    d = np.diff(np.r_[0, a, 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


# --------------------------------------------------------------------------------------------
# storm pool
# --------------------------------------------------------------------------------------------
def build_pool(site, c, tracks, series):
    """All storms of 2000-2025 whose centre came within select_km of the site point. For each: the modelled
    10-min wind (kt) at the point (baseline: radius scale 1, no shift) and the real ERA5 wind, gust and Hs at the
    site, for window_h hours either side of the closest approach."""
    lat, lon = site.lat, site.lon
    close = wty.closest_fix(tracks, lat, lon)
    cand = close[close.dist_km <= c.select_km + 100]        # fixes are 3-6 h apart, so keep some margin
    off = pd.Timedelta(hours=c.window_h)
    storms = []
    for r_ in cand.itertuples():
        trk = wty.hourly_storm(tracks[tracks.SID == r_.SID], r_.NAME, int(r_.SEASON))
        if trk is None:
            continue
        w, r = wty.field_wind(trk, lat, lon)
        if r.min() > c.select_km or w.dropna().empty:
            continue
        near = r.idxmin()
        win = pd.date_range(near - off, near + off, freq="h")
        era = series.reindex(win)
        storms.append(dict(
            name=str(r_.NAME), season=int(r_.SEASON), sid=r_.SID, near=near, trk=trk,
            km=float(r.min()), vmax=float(trk.vmax.max()) if trk.vmax.notna().any() else np.nan,
            wind=w.reindex(win).fillna(0.0).values.astype(float),
            e_wind=era["wind"].values.astype(float), e_gust=era["gust"].values.astype(float),
            e_hs=era["hs"].values.astype(float),
            ok=era[["wind", "gust", "hs"]].notna().all(axis=1).values,
            h0=noleap_hour(near), in_train=bool(site.train[0] <= near.year <= site.train[1])))
        storms[-1]["peak"] = float(storms[-1]["wind"].max())
    storms.sort(key=lambda s: s["near"])
    return storms


def pick_pool(storms, c):
    """The storms that may be inserted: the named ones, or every training-year storm."""
    if c.storms:
        want = {(s.split(":")[0].strip().upper(), int(s.split(":")[1])) for s in c.storms.split(",")}
        pool = [s for s in storms if (s["name"].upper(), s["season"]) in want]
        missing = want - {(s["name"].upper(), s["season"]) for s in pool}
        if missing:
            raise SystemExit(f"not found within {c.select_km:.0f} km of the site: {sorted(missing)}")
    else:
        pool = [s for s in storms if s["in_train"]]
    return [s for s in pool if s["peak"] > 0 and s["ok"].any()]


def storm_wind(site, s, c, east_km=0.0, north_km=0.0):
    """Modelled 10-min wind (kt) at the site over the storm's window, for the storm moved (east, north) km and
    its radius scaled. (0, 0) with radius scale 1 is the baseline (the real track)."""
    if east_km == 0.0 and north_km == 0.0 and c.rmax_scale == 1.0:
        return s["wind"]
    # moving the track by (e, n) is the same as moving the site point by (-e, -n)
    lat = site.lat - north_km / wty.KM_PER_DEG
    lon = site.lon - east_km / (wty.KM_PER_DEG * np.cos(np.radians(site.lat)))
    w, _ = wty.field_wind(s["trk"], lat, lon, rmax_scale=c.rmax_scale)
    off = pd.Timedelta(hours=c.window_h)
    return w.reindex(pd.date_range(s["near"] - off, s["near"] + off, freq="h")).fillna(0.0).values.astype(float)


# --------------------------------------------------------------------------------------------
# background, schedule, insertion
# --------------------------------------------------------------------------------------------
def make_background(train_arr, mask, c, rng):
    """7-day block bootstrap, shape (years, 8760, 3). masked: blocks with storm hours are not drawn."""
    ny = train_arr.shape[0]
    starts = list(range(0, HOURS, BLOCK_H))
    pools, n_short = [], 0
    for s in starts:
        n_masked = mask[:, s:s + BLOCK_H].sum(axis=1)
        if c.background == "asis":
            ok = np.arange(ny)
        else:
            ok = np.flatnonzero(n_masked == 0)
            if len(ok) < c.min_eligible:                    # too few storm-free years: take the least affected
                ok = np.argsort(n_masked, kind="stable")[:c.min_eligible]
                n_short += 1
        pools.append(ok)
    out = np.empty((c.years, HOURS, 3), dtype=np.float32)
    for yi in range(c.years):
        for s, ok in zip(starts, pools):
            y = ok[rng.integers(len(ok))]
            out[yi, s:s + BLOCK_H] = train_arr[y, s:s + BLOCK_H]
    return out, n_short, len(starts), [len(p) for p in pools]


def make_schedule(pool, n_train_storms, n_train_years, c, rng):
    """[(synthetic year, pool index, time shift in days, track shift east km, north km)], drawn once, so every
    intensity set gets the same storms."""
    rate = n_train_storms / n_train_years * c.rate_scale
    fixed = c.n_storms if c.n_storms is not None else (1 if c.storms else None)
    sched = []
    for yi in range(c.years):
        n = fixed if fixed is not None else int(rng.poisson(rate))
        for _ in range(n):
            pi = int(rng.integers(len(pool)))
            jd = int(rng.integers(-c.date_jitter_days, c.date_jitter_days + 1)) if c.date_jitter_days else 0
            e, nn = c.shift_km
            if c.shift_sd_km > 0:
                e += float(rng.normal(0.0, c.shift_sd_km))
                nn += float(rng.normal(0.0, c.shift_sd_km))
            sched.append((yi, pi, jd, e, nn))
    return sched, rate


def scenario_winds(site, sched, pool, c):
    """Modelled wind (kt, over the window) of every scheduled storm: baseline geometry changed by the track shift
    and the radius scale. Computed once, reused for every intensity."""
    cache, out = {}, []
    for yi, pi, jd, e, n in sched:
        key = (pi, round(e, 1), round(n, 1))
        if key not in cache:
            cache[key] = storm_wind(site, pool[pi], c, e, n)
        out.append(cache[key])
    return out


def gust_factor_cap(pool):
    """95th percentile of ERA5 gust / wind at winds of 30 kt or more in the pool windows (1.6 if there are no such hours)."""
    w = np.concatenate([s["e_wind"][s["ok"]] for s in pool])
    g = np.concatenate([s["e_gust"][s["ok"]] for s in pool])
    sel = w >= GUST_REF_KT
    return float(np.percentile(g[sel] / w[sel], GUST_REF_PCT)) if sel.sum() >= 20 else 1.6


def storm_response(s, ov1, c, hs_cap, gf_cap):
    """Wind, gust (kt) and Hs (m) over the window: the real storm, changed by (scenario - real) modelled wind."""
    e0, g0, h0 = s["e_wind"], s["e_gust"], s["e_hs"]
    dw = ov1 - s["wind"]
    w1 = np.maximum(e0 + dw, 0.0)
    gf = np.minimum(g0 / np.maximum(e0, 5.0), gf_cap)           # that hour's gust factor, not above the cap
    g1 = np.maximum(np.minimum(g0 + gf * (w1 - e0), np.maximum(g0, gf_cap * w1)), w1)   # never above the cap x wind, unless the real gust already was
    ratio = np.maximum(w1, MIN_WIND_KT) / np.maximum(e0, MIN_WIND_KT)
    h1 = np.minimum(h0 * ratio ** c.hs_exponent, np.maximum(h0, hs_cap))
    return w1, g1, h1


def insert_storms(bg, sched, pool, winds, k, c, hs_cap, gf_cap):
    arr = bg.copy()
    off = np.arange(-c.window_h, c.window_h + 1)
    for (yi, pi, jd, e, n), w_s in zip(sched, winds):
        s = pool[pi]
        w1, g1, h1 = storm_response(s, k * w_s, c, hs_cap, gf_cap)
        idx = s["h0"] + jd * 24 + off
        ok = (idx >= 0) & (idx < HOURS) & s["ok"]
        i = idx[ok]
        arr[yi, i, 0] = w1[ok]
        arr[yi, i, 1] = g1[ok]
        arr[yi, i, 2] = h1[ok]
    return arr


# --------------------------------------------------------------------------------------------
# check printout
# --------------------------------------------------------------------------------------------
def summarize(name, arr, rec_train, rec_all, show_exceed=True):
    a = np.asarray(arr, dtype=float)
    flat = a.reshape(-1, 3)
    lv = cfg.to_level(flat[:, 0], flat[:, 1], flat[:, 2])
    share = np.bincount(lv, minlength=4) / lv.size * 100
    d3 = spell_lengths(lv >= 3)
    ann = a.max(axis=1)                                     # (years, 3): annual max wind, gust, Hs
    ex = "    -     -       -     -"
    if show_exceed:
        ex = (f"{(ann[:, 1] > rec_train[1] + EXCEED_TOL[1]).mean() * 100:5.1f} {(ann[:, 1] > rec_all[1] + EXCEED_TOL[1]).mean() * 100:5.1f}   "
              f"{(ann[:, 2] > rec_train[2] + EXCEED_TOL[2]).mean() * 100:5.1f} {(ann[:, 2] > rec_all[2] + EXCEED_TOL[2]).mean() * 100:5.1f}")
    return (f"{name:<22s} {share[0]:5.1f} {share[1]:5.1f} {share[2]:5.1f} {share[3]:5.2f}  "
            f"{len(d3) / a.shape[0]:5.1f} {d3.mean() if len(d3) else float('nan'):6.1f}  "
            f"{np.median(ann[:, 0]):5.1f} {ann[:, 0].max():5.1f}  {np.median(ann[:, 1]):5.1f} {ann[:, 1].max():5.1f}  "
            f"{np.median(ann[:, 2]):5.2f} {ann[:, 2].max():5.2f}   {ex}")


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Insert typhoons into the block-bootstrap background")
    ap.add_argument("--site", required=True, help="site label in sites.json (A, B, ...)")
    ap.add_argument("--pool-only", action="store_true", help="build the storm pool and compare it with ERA5, then stop")
    ap.add_argument("--years", type=int, default=500, help="synthetic years")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--background", choices=("masked", "asis"), default="masked",
                    help="masked: draw only storm-free blocks (default); asis: plain bootstrap incl. real storm hours")
    ap.add_argument("--min-eligible", type=int, default=5, help="storm-free years a block position needs")
    ap.add_argument("--select", type=float, default=370.0, help="storm pool: centre within this many km (default 370 = 200 NM)")
    ap.add_argument("--window", type=int, default=48, help="hours either side of the closest approach")
    ap.add_argument("--rate-scale", type=float, default=1.0, help="x the observed number of storms per year")
    ap.add_argument("--n-storms", type=int, default=None, help="exactly this many storms in every year (overrides the rate)")
    ap.add_argument("--storms", default=None, help="explicit pool, e.g. MAYSAK:2020,HAISHEN:2020 (any storm of 2000-2025; "
                                                  "1 storm per year unless --n-storms is given)")
    ap.add_argument("--date-jitter-days", type=int, default=0, help="shift each storm in time by up to +- this many days")
    ap.add_argument("--intensity", default="1.0,1.1,1.2", help="modelled storm wind multipliers, one scenario set each")
    ap.add_argument("--rmax-scale", type=float, default=1.0, help="storm radius scale (0.56 / 1.0 / 1.83)")
    ap.add_argument("--shift-km", default="0,0", help="move every storm track E,N km, e.g. 0,-60 (60 km south)")
    ap.add_argument("--shift-sd-km", type=float, default=0.0, help="also move each storm at random, sd in km in each direction")
    ap.add_argument("--hs-exponent", type=float, default=1.5, help="Hs grows with (wind'/wind)^this (assumption)")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--save-background", action="store_true", help="also save the background without storms")
    args = ap.parse_args()

    import weather_sites as ws
    site = ws.load_site(args.site)
    c = StormConfig(years=args.years, seed=args.seed, background=args.background, min_eligible=args.min_eligible,
                    select_km=args.select, window_h=args.window, rate_scale=args.rate_scale, n_storms=args.n_storms,
                    storms=args.storms, date_jitter_days=args.date_jitter_days,
                    intensity=tuple(float(x) for x in args.intensity.split(",")), rmax_scale=args.rmax_scale,
                    shift_km=tuple(float(x) for x in args.shift_km.split(",")), shift_sd_km=args.shift_sd_km,
                    hs_exponent=args.hs_exponent, tag=f"_{args.tag}" if args.tag else "")
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    series = pd.read_csv(site.series_csv, index_col=0, parse_dates=True)
    t0, t1 = site.train
    n_ty = t1 - t0 + 1

    storms = build_pool(site, c, wty.load_tracks(), series)
    train_storms = [s for s in storms if s["in_train"]]
    pool = pick_pool(storms, c)

    say(f"Site {site.label}: storms of 2000-2025 within {c.select_km:.0f} km of the site point: {len(storms)}; "
        f"in the training years {t0}-{t1}: {len(train_storms)} ({len(train_storms) / n_ty:.2f} per year)")
    say(f"Pool for insertion: {len(pool)} storms" + (f" (named: {c.storms})" if c.storms else " (all training-year storms)"))
    top = sorted(pool, key=lambda s: -s["peak"])[:5]
    say("  strongest at the site point (modelled 10-min wind, kt): " +
        ", ".join(f"{s['name']} {s['season']} {s['peak']:.0f} ({s['km']:.0f} km)" for s in top))
    pk = pd.DataFrame([dict(km=s["km"], model=s["peak"], wind=np.nanmax(s["e_wind"]), gust=np.nanmax(s["e_gust"]),
                            hs=np.nanmax(s["e_hs"])) for s in pool if s["ok"].any()])
    near = pk[pk.km <= 100]
    if len(near):
        q = (near.model / near.wind).quantile([.1, .5, .9])
        say(f"  storms within 100 km: {len(near)}; peak modelled wind / peak ERA5 wind in the window: median {q[.5]:.2f} "
            f"(10th-90th {q[.1]:.2f}-{q[.9]:.2f}); ERA5 peaks (medians): wind {near.wind.median():.0f} kt, "
            f"gust {near.gust.median():.0f} kt, Hs {near.hs.median():.1f} m")
    hs_cap = float(HS_CAP_FACTOR * pk.hs.max())
    gf_cap = gust_factor_cap(pool)
    say(f"  Hs cap {hs_cap:.1f} m ({HS_CAP_FACTOR:g} x the largest Hs in the pool windows, {pk.hs.max():.1f} m); "
        f"gust factor cap {gf_cap:.2f} (ERA5 gust / wind, {GUST_REF_PCT}th percentile at {GUST_REF_KT:g} kt or more)")

    folder = site.results_dir
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(storm=f"{s['name']} {s['season']}", closest_approach=s["near"], km_at_closest=round(s["km"]),
                       model_peak_wind_kt=round(s["peak"], 1), era5_peak_wind_kt=round(float(np.nanmax(s["e_wind"])), 1),
                       era5_peak_gust_kt=round(float(np.nanmax(s["e_gust"])), 1),
                       era5_peak_hs_m=round(float(np.nanmax(s["e_hs"])), 2), vmax_kt=s["vmax"],
                       in_train=s["in_train"], in_pool=s in pool) for s in storms]).to_csv(
        folder / f"storm_pool{c.tag}.csv", index=False)
    if args.pool_only:
        say(f"\nsaved {folder.relative_to(HERE)}/storm_pool{c.tag}.csv (pool only, no scenarios written)")
        return

    # background
    df = series[["wind", "gust", "hs"]]
    train_arr = to_years(df, t0, t1)
    all_arr = to_years(df, 2000, 2025)
    m = pd.Series(False, index=df.index)
    off = pd.Timedelta(hours=c.window_h)
    for s in train_storms:
        m.loc[s["near"] - off:s["near"] + off] = True
    mask = to_years(m.to_frame("m"), t0, t1)[..., 0].astype(bool)
    say(f"\nBackground: {c.years} years, {c.background}, seed {c.seed}; real storm hours masked in the training years: "
        f"{mask.mean() * 100:.1f}% of hours")
    bg, n_short, n_blocks, n_ok = make_background(train_arr, mask, c, np.random.default_rng(c.seed))
    say(f"  storm-free years per block position: min {min(n_ok)}, median {int(np.median(n_ok))}, of {train_arr.shape[0]}; "
        f"positions below {c.min_eligible}: {n_short} of {n_blocks}")

    # storms
    sched, rate = make_schedule(pool, len(train_storms), n_ty, c, np.random.default_rng(c.seed + 1))
    say("Storms: " + (f"exactly {c.n_storms if c.n_storms is not None else 1} per year" if (c.n_storms is not None or c.storms)
                      else f"Poisson, {rate:.2f} per year (observed x {c.rate_scale:g})") +
        f"; {len(sched)} storms in {c.years} years")
    say(f"  modelled change: radius scale {c.rmax_scale:g}; track shift {c.shift_km[0]:g} E, {c.shift_km[1]:g} N km"
        f" + random sd {c.shift_sd_km:g} km; date shift +-{c.date_jitter_days} d; window +-{c.window_h} h; "
        f"Hs exponent {c.hs_exponent:g}")
    if c.shift_sd_km > 0 or c.shift_km != (0.0, 0.0) or c.rmax_scale != 1.0:
        say("  computing the modelled wind of the changed storms ...")
    winds = scenario_winds(site, sched, pool, c)

    rec_train = train_arr.reshape(-1, 3).max(axis=0)
    rec_all = all_arr.reshape(-1, 3).max(axis=0)
    say("\nColumns: share of hours at level 0/1/2/3 (%), level-3 spells per year and mean length (h), annual maximum wind, gust (kt) and "
        "Hs (m), each as median and largest,")
    say("then the share of years whose annual maximum gust / Hs is above the record of the training years / of 2000-2025 (by more than the printed resolution).")
    say("A resampler can replay the record but not beat it, so at x1.0 without changes this should be about 0%; larger shares come from the changed storms.")
    say(f"Record (training years / 2000-2025): wind {rec_train[0]:.1f} / {rec_all[0]:.1f} kt, gust {rec_train[1]:.1f} / {rec_all[1]:.1f} kt, "
        f"Hs {rec_train[2]:.2f} / {rec_all[2]:.2f} m")
    say(f"{'set':<22s} {'L0':>5s} {'L1':>5s} {'L2':>5s} {'L3':>5s}  {'sp/yr':>5s} {'mean h':>6s}  "
        f"{'wndmd':>5s} {'wndmx':>5s}  {'gstmd':>5s} {'gstmx':>5s}  {'Hs md':>5s} {'Hs mx':>5s}   {'g>trn':>5s} {'g>all':>5s}   {'H>trn':>5s} {'H>all':>5s}")
    say(summarize("real, training years", train_arr, rec_train, rec_all, show_exceed=False))
    say(summarize(f"background ({c.background})", bg, rec_train, rec_all))

    data_dir = site.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(year=yi, storm=f"{pool[pi]['name']} {pool[pi]['season']}", hour_of_year=pool[pi]["h0"] + jd * 24,
                       time_shift_days=jd, track_shift_east_km=round(e, 1), track_shift_north_km=round(n, 1))
                  for yi, pi, jd, e, n in sched]).to_csv(data_dir / f"storm_log{c.tag}.csv", index=False)
    for k in c.intensity:
        out = insert_storms(bg, sched, pool, winds, k, c, hs_cap, gf_cap)
        say(summarize(f"+ storms x{k:g}", out, rec_train, rec_all))
        np.save(data_dir / f"storm_scenario{c.tag}_x{k:g}.npy", out.reshape(-1, 3).astype(np.float32))
    if args.save_background:
        np.save(data_dir / f"storm_background{c.tag}.npy", bg.reshape(-1, 3).astype(np.float32))

    say(f"\nsaved in {data_dir.relative_to(HERE)}: storm_scenario{c.tag}_x<intensity>.npy (hours, 3), storm_log{c.tag}.csv")
    say(f"saved in {folder.relative_to(HERE)}: storm_pool{c.tag}.csv, storm_check{c.tag}.txt")
    (folder / f"storm_check{c.tag}.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
