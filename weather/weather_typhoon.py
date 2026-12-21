"""Typhoon wind field for any site: storm list, wind field checked against buoys, radius fit.

Replaces weather_07_typhoons.py, weather_08_holland.py and weather_09_radius.py (same method and
parameters, but the point comes from sites.json instead of being fixed at one port).

Run from the weather folder:
    python weather_typhoon.py list   --site A                    # storms that pass within 370 km of the site point
    python weather_typhoon.py field  --site C                    # modelled wind at each buoy against the buoy
    python weather_typhoon.py field  --site C --select 150 --window 48
    python weather_typhoon.py field  --site A --storms MAEMI:2003,CHABA:2016
    python weather_typhoon.py radius --site A                    # fit of the radius of maximum wind
Without --site, list and radius use the old fixed point (35.0, 129.0). field needs --site (it uses the
site's buoys and its hourly series).

What field does: for every storm whose track passes within --select km of a buoy, the Holland wind field
is evaluated AT THE BUOY (not at the ERA5 point) from the IBTrACS track, and its peak 10-min wind and gust
within +-window hours of the closest approach is compared with the buoy's peak. The ERA5 peak at the site
point is shown as a reference. This is a validation only: nothing is fitted to the buoy.
Buoy positions come from buoy_stations.csv (seven are approximate, +-10-15 km).

Method and parameters are those of the old weather_08_holland.py (status in the comments).
Results go to the site's results folder (typhoons.csv, typhoon_field.csv).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import weather_tools as wt

HERE = Path(__file__).parent
BUSAN = (35.0, 129.0)                 # old fixed point, used when no --site is given

# --- parameters (status in the method note) ---------------------------------
P_AMBIENT = 1010.0      # hPa, Assumed
RHO = 1.15              # kg/m3, air density, Assumed
USA_TO_10MIN = 0.93     # 1-min to 10-min, at-sea: Harper et al. 2010, Table 1.2
HEIGHT_FACTOR = 1.10    # buoy wind sensor (3.6-4.4 m at all KMA stations in the station list) to 10 m; range 1.08-1.12
GUST_AT_SEA = 1.23      # G(3 s, 600 s), at-sea: Harper et al. 2010, Table 1.1
GUST_OFF_SEA = 1.38     # G(3 s, 600 s), off-sea (sensitivity)
# Storm motion is added as a vector times R*r / (R^2 + r^2): 0.5 at the radius of maximum
# wind, falling with distance (Jelesnianski 1966 form, as used in Zhao et al. 2021, Eq. 14).
INFLOW_OUTER_DEG = 25.0  # inflow angle in the outer region: Harper and Holland 1999, p. 3
INFLOW_FULL_AT = 2.0     # inflow rises linearly from 0 at Rmax to its outer value at this multiple: Assumed
RMAX_DEFAULT_KM = 50.0   # used only where a storm has no radius at all, Assumed
RMAX_SCALES = (0.56, 1.0, 1.83)  # 10th/90th percentile of the radius-fit error (radius mode), Derived
NMI, KT = 1.852, 0.514444        # km per nmi, m/s per kt
OMEGA = 7.2921e-5
KM_PER_DEG = 111.19


def km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (arrays allowed)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


# --- track data ---------------------------------------------------------------
TRACK_COLS = ["SID", "SEASON", "NAME", "ISO_TIME", "LAT", "LON", "USA_WIND", "USA_RMW", "USA_PRES",
              "TOKYO_WIND", "TOKYO_PRES", "KMA_WIND", "STORM_SPEED"]


def load_tracks():
    path = HERE / "data" / "ibtracs.WP.list.v04r01.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found (IBTrACS western Pacific file).")
    d = pd.read_csv(path, usecols=TRACK_COLS, skiprows=[1], low_memory=False)   # row 2 holds the units
    d["ISO_TIME"] = pd.to_datetime(d["ISO_TIME"])
    for c in TRACK_COLS[4:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[(d.ISO_TIME >= "2000-01-01") & (d.ISO_TIME < "2026-01-01")].copy()


def closest_fix(d, lat, lon):
    """Closest reported track point of each storm to (lat, lon)."""
    d = d.assign(dist_km=km(lat, lon, d.LAT.values, d.LON.values))
    return d.loc[d.groupby("SID").dist_km.idxmin()].copy()


# --- Holland wind field (as weather_08_holland.py) -------------------------------
def holland_speed(r_km, vmax_kt, pc_hpa, rmax_km, lat):
    """Axisymmetric 10 m wind (kt) at radius r: Holland (1980) shape, scaled so the
    peak equals the observed Vmax. B = 2 - (Pc - 900) / 160 (limits 1.0 to 2.5)."""
    B = np.clip(2.0 - (pc_hpa - 900.0) / 160.0, 1.0, 2.5)
    dp = max(P_AMBIENT - pc_hpa, 1.0) * 100.0   # keep positive for weak storms
    f = 2 * OMEGA * np.sin(np.radians(lat))

    def shape(r):
        r = np.maximum(r, 1.0) * 1000.0
        x = (rmax_km * 1000.0 / r) ** B
        return np.sqrt(B / RHO * dp * x * np.exp(-x) + (r * f / 2) ** 2) - r * f / 2

    grid = np.linspace(2, 600, 600)
    peak = shape(grid).max()
    return vmax_kt * shape(r_km) / peak


def hourly_storm(d, name, year):
    s = d[(d.NAME == name) & (d.SEASON == year)].sort_values("ISO_TIME")
    s = s.drop_duplicates("ISO_TIME")
    if len(s) < 2:
        return None
    # wind at 10 min: JMA first, then KMA, then USA 1-min x 0.93
    v = s.TOKYO_WIND.fillna(s.KMA_WIND).fillna(s.USA_WIND * USA_TO_10MIN)
    p = s.TOKYO_PRES.fillna(s.USA_PRES)
    rm = s.USA_RMW * NMI
    t = s.ISO_TIME.values.astype("datetime64[h]")
    hours = np.arange(t[0], t[-1] + np.timedelta64(1, "h"), dtype="datetime64[h]")
    th = (t - t[0]).astype(float)
    hh = (hours - t[0]).astype(float)

    def interp(x, y):
        ok = ~np.isnan(y)
        if ok.sum() < 2:
            return np.full(hh.shape, np.nan)
        out = np.interp(hh, x[ok], y[ok])
        out[(hh < x[ok][0]) | (hh > x[ok][-1])] = np.nan      # no extrapolation
        return out

    out = pd.DataFrame({
        "lat": interp(th, s.LAT.values), "lon": interp(th, s.LON.values),
        "vmax": interp(th, v.values), "pc": interp(th, p.values),
        "rmax": interp(th, rm.values)}, index=pd.DatetimeIndex(hours))
    # radius: interpolated along the track; held at its first/last value outside the reported range;
    # the default only if the storm has no radius at all
    out["rmax"] = RMAX_DEFAULT_KM if out.rmax.isna().all() else out.rmax.ffill().bfill()
    return out


def field_wind(trk, lat_p, lon_p, rmax_scale=1.0, split_motion=True):
    """Modelled 10-min mean wind (kt) at the point (lat_p, lon_p), hour by hour, and the distance (km)
    from the storm centre.
    split_motion=True (default): the profile peak is the IBTrACS maximum wind minus the motion
    contribution at the radius of maximum wind (0.5 x forward speed), so profile plus motion peaks at
    about the IBTrACS value. split_motion=False: motion is added on top (upper variant)."""
    dx = (lon_p - trk.lon) * np.cos(np.radians(lat_p)) * KM_PER_DEG     # storm -> point, east
    dy = (lat_p - trk.lat) * KM_PER_DEG                                 # storm -> point, north
    r = np.hypot(dx, dy)
    ux = trk.lon.diff().bfill() * np.cos(np.radians(trk.lat)) * KM_PER_DEG   # storm motion, km/h
    uy = trk.lat.diff().bfill() * KM_PER_DEG
    uy, ux = uy.where(uy.notna(), 0), ux.where(ux.notna(), 0)
    rh_x, rh_y = dx / r.clip(lower=1), dy / r.clip(lower=1)             # unit radial
    rmax_h = (trk.rmax * rmax_scale).values
    ramp = np.clip((r.values / rmax_h - 1.0) / (INFLOW_FULL_AT - 1.0), 0.0, 1.0)
    ph = np.radians(INFLOW_OUTER_DEG * ramp)                            # radius-dependent inflow
    wx = np.cos(ph) * (-rh_y) - np.sin(ph) * rh_x                       # cyclonic, inflow
    wy = np.cos(ph) * rh_x - np.sin(ph) * rh_y
    speed_kt = np.hypot(ux, uy) / 1.852                                 # forward speed, kt
    vmax_eff = trk.vmax - 0.5 * speed_kt if split_motion else trk.vmax
    vmax_eff = np.maximum(vmax_eff, 0.5 * trk.vmax)                     # guard for fast storms
    v = np.array([holland_speed(r.iloc[i], vmax_eff.iloc[i], trk.pc.iloc[i],
                                trk.rmax.iloc[i] * rmax_scale, trk.lat.iloc[i])
                  if not np.isnan(trk.vmax.iloc[i] + trk.pc.iloc[i]) else np.nan
                  for i in range(len(trk))])
    share = rmax_h * r.values / (rmax_h ** 2 + r.values ** 2)           # Jelesnianski factor
    c_kt = share * speed_kt
    tx, ty = ux / np.hypot(ux, uy).clip(lower=1e-6), uy / np.hypot(ux, uy).clip(lower=1e-6)
    total_x = v * wx + c_kt * tx
    total_y = v * wy + c_kt * ty
    return pd.Series(np.hypot(total_x, total_y), index=trk.index), r


# --- site and buoy positions ---------------------------------------------------
def site_point(args):
    if args.site:
        import weather_sites as ws
        site = ws.load_site(args.site)
        return site, site.lat, site.lon
    return None, BUSAN[0], BUSAN[1]


def buoy_positions():
    path = HERE / "buoy_stations.csv"
    if not path.exists():
        raise SystemExit("buoy_stations.csv not found (station, lat, lon).")
    bs = pd.read_csv(path, dtype={"station": str})
    return {r.station: (float(r.lat), float(r.lon)) for r in bs.itertuples() if pd.notna(r.lat) and pd.notna(r.lon)}


# --- mode: list ----------------------------------------------------------------
def run_list(args):
    site, lat, lon = site_point(args)
    d = load_tracks()
    closest = closest_fix(d, lat, lon)
    years = 26
    print(f"storms 2000-2025: {d.SID.nunique()}   point {lat}, {lon}" + (f"   (site {site.label})" if site else ""))
    for R in (200, 370, 500):
        n = int((closest.dist_km <= R).sum())
        print(f"closest point within {R} km: {n} storms ({n / years:.2f} per year)")
    near = closest[closest.dist_km <= args.radius].sort_values("ISO_TIME")
    out = near.rename(columns={
        "SEASON": "year", "NAME": "name", "ISO_TIME": "time_utc", "TOKYO_WIND": "jma_wind10_kt",
        "KMA_WIND": "kma_wind10_kt", "USA_WIND": "usa_wind1_kt", "TOKYO_PRES": "jma_pres_hpa",
        "USA_RMW": "rmw_nmi", "STORM_SPEED": "speed_kt",
    })[["year", "name", "time_utc", "dist_km", "jma_wind10_kt", "kma_wind10_kt",
        "usa_wind1_kt", "jma_pres_hpa", "rmw_nmi", "speed_kt"]]
    out["dist_km"] = out["dist_km"].round(0)
    folder = site.results_dir if site else HERE / "results"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "typhoons.csv"
    out.to_csv(path, index=False)
    print(f"\nwithin {args.radius:.0f} km, in time order (saved to {path.relative_to(HERE)}):")
    print(out.to_string(index=False))


# --- mode: field ---------------------------------------------------------------
def run_field(args):
    if not args.site:
        raise SystemExit("field needs --site (it uses the site's buoys and series).")
    site, lat, lon = site_point(args)
    d = load_tracks()
    pos = buoy_positions()
    buoys = [b for b in site.buoys if b.id in pos]
    if not buoys:
        raise SystemExit("none of the site's buoys has a position in buoy_stations.csv")
    era = pd.read_csv(site.series_csv, index_col=0, parse_dates=True)

    if args.storms:
        chosen = [(s.split(":")[0].upper(), int(s.split(":")[1])) for s in args.storms.split(",")]
    else:       # storms whose closest reported fix to any buoy is within select + 100 km (fixes are 3-6 h apart)
        keys = set()
        for b in buoys:
            c = closest_fix(d, *pos[b.id])
            for r in c[c.dist_km <= args.select + 100].itertuples():
                keys.add((r.NAME, int(r.SEASON)))
        chosen = sorted(keys, key=lambda k: k[1])

    rows = []
    for name, year in chosen:
        trk = hourly_storm(d, name, year)
        if trk is None:
            continue
        for b in buoys:
            blat, blon = pos[b.id]
            w, r = field_wind(trk, blat, blon)
            if r.min() > args.select or w.dropna().empty:
                continue
            near = r.idxmin()
            win = slice(near - pd.Timedelta(hours=args.window), near + pd.Timedelta(hours=args.window))
            try:
                bd = wt.load_buoy(b.id, HERE / "data")
            except SystemExit:
                continue
            bw = bd.loc[win]
            nvalid = int(bw.w.notna().sum())
            e = era.loc[win]
            mw = w.loc[win].max()
            rows.append({
                "storm": f"{name} {year}", "buoy": b.id, "primary": b.primary, "km_buoy": round(float(r.min())),
                "vmax_kt": round(float(trk.vmax.loc[near]), 0) if not np.isnan(trk.vmax.loc[near]) else np.nan,
                "buoy_hours": nvalid,
                "buoy_wind": bw.w.max() if nvalid else np.nan, "buoy_gust": bw.g.max() if nvalid else np.nan,
                "model_wind": mw, "model_gust": mw * GUST_AT_SEA,
                "era5_wind": e.wind.max() if len(e) else np.nan, "era5_gust": e.gust.max() if len(e) else np.nan,
                "dt_h": ((w.loc[win].idxmax() - bw.w.idxmax()) / pd.Timedelta(hours=1)) if nvalid else np.nan,
            })
    if not rows:
        print("no storm passes within the selection distance of the site's buoys with data.")
        return
    df = pd.DataFrame(rows)
    hf = args.height_factor
    df["buoy_wind_10m"] = df["buoy_wind"] * hf       # buoy_wind / buoy_gust stay raw in the csv
    df["buoy_gust_10m"] = df["buoy_gust"] * hf
    for a, b_ in (("model_wind", "buoy_wind"), ("model_gust", "buoy_gust"),
                  ("era5_wind", "buoy_wind"), ("era5_gust", "buoy_gust")):
        name = f"{a.split('_')[0]}/buoy {a.split('_')[1]}"
        df[name] = df[a] / (df[b_] * hf)               # buoy brought to 10 m
        df[name + " raw"] = df[a] / df[b_]             # no height factor
    folder = site.results_dir
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "typhoon_field.csv"
    df.to_csv(path, index=False)

    pd.set_option("display.width", 220)
    show = df[["storm", "buoy", "primary", "km_buoy", "vmax_kt", "buoy_hours", "buoy_wind_10m", "model_wind",
               "era5_wind", "buoy_gust_10m", "model_gust", "era5_gust", "dt_h"]].round(1)
    print(f"Site {site.label}: storms within {args.select:.0f} km of a buoy, peak within +-{args.window} h "
          f"of the closest approach (kt). model = Holland field at the buoy; era5 = site point (reference); "
          f"buoy = peak buoy value x{hf:.2f} (sensor height to 10 m).")
    print(show.to_string(index=False))
    # Selection uses only the distance and the amount of buoy data, not the buoy value (choosing storms by
    # their buoy peak would bias the ratio). Beyond about 100 km the storm field is weak and the real wind is
    # mostly the background monsoon or pressure-gradient wind, which the storm model does not include; there the
    # model is not expected to match, because the overlay would be combined with the background wind.
    have = df[df.buoy_hours >= 12]
    for lab, grp in (("close (buoy within 100 km of the storm centre)", have[have.km_buoy <= 100]),
                     ("farther (100 km up to the selection distance)", have[have.km_buoy > 100])):
        print(f"\n{lab}: {len(grp)} storm-buoy pairs with at least 12 valid buoy hours")
        if not len(grp):
            continue
        for name, col in (("model wind / buoy wind", "model/buoy wind"), ("model gust / buoy gust", "model/buoy gust"),
                          ("ERA5 wind / buoy wind", "era5/buoy wind"), ("ERA5 gust / buoy gust", "era5/buoy gust")):
            x = grp[col].replace([np.inf, -np.inf], np.nan).dropna()
            print(f"  {name:24s} median {x.median():.2f}   10th-90th percentile {x.quantile(.1):.2f}-{x.quantile(.9):.2f}")
        w25 = ((grp["model/buoy wind"] > 0.75) & (grp["model/buoy wind"] < 1.25)).mean()
        print(f"  model wind within 25% of the buoy in {100 * w25:.0f}% of these pairs")
        if hf != 1.0:
            mr = grp["model/buoy wind raw"].replace([np.inf, -np.inf], np.nan).dropna()
            er = grp["era5/buoy wind raw"].replace([np.inf, -np.inf], np.nan).dropna()
            w25r = ((grp["model/buoy wind raw"] > 0.75) & (grp["model/buoy wind raw"] < 1.25)).mean()
            print(f"  raw buoy, no height factor: model wind / buoy wind median {mr.median():.2f}, "
                  f"ERA5 wind / buoy wind median {er.median():.2f}, model within 25% in {100 * w25r:.0f}%")
    print(f"\nsaved {path.relative_to(HERE)}")
    print("buoy peak uses the quality-controlled hourly values (a sensor that fails in the storm leaves gaps, "
          "so the buoy peak can be too low).")
    print(f"buoy wind and gust are multiplied by {hf:.2f} to bring them from the sensor height (3.6-4.4 m at all KMA stations "
          "in the station list) to 10 m, like the model; range of the factor 1.08-1.12. The csv keeps the raw peaks "
          "(buoy_wind, buoy_gust) and the '... raw' ratios.")


# --- mode: radius --------------------------------------------------------------
def run_radius(args):
    site, lat, lon = site_point(args)
    RADIUS_KM, PC_MAX = 800.0, 1000.0
    N_FOLDS, N_BOOT, SEED, SIMPLER_WITHIN = 5, 1000, 0, 0.01
    VALIDATION = [("MAEMI", 2003), ("SONGDA", 2004), ("SANBA", 2012), ("CHABA", 2016),
                  ("MAYSAK", 2020), ("HAISHEN", 2020), ("HINNAMNOR", 2022)]
    d = load_tracks()
    d["dist_km"] = km(lat, lon, d.LAT.values, d.LON.values)
    d["pc"] = d.TOKYO_PRES.fillna(d.USA_PRES)          # JMA pressure first, else US
    d["rmw_km"] = d.USA_RMW * NMI
    s = d[(d.dist_km <= RADIUS_KM) & (d.pc < PC_MAX) & (d.rmw_km > 0)].dropna(
        subset=["rmw_km", "pc", "LAT"]).reset_index(drop=True)
    s["dp"] = P_AMBIENT - s.pc
    y = np.log(s.rmw_km.values)
    print(f"point {lat}, {lon}   points: {len(s)}   storms: {s.SID.nunique()}   years: {s.SEASON.min()}-{s.SEASON.max()}")
    print(f"IBTrACS Rmax in the sample: median {s.rmw_km.median():.0f} km, "
          f"10th-90th percentile {s.rmw_km.quantile(.1):.0f}-{s.rmw_km.quantile(.9):.0f} km")
    print("note: USA_RMW is reported in whole nautical miles, often rounded to 5 or 10.\n")

    MODELS = {
        "constant":     lambda t: np.ones((len(t), 1)),
        "pressure":     lambda t: np.column_stack([np.ones(len(t)), t.dp.values]),
        "pressure+lat": lambda t: np.column_stack([np.ones(len(t)), t.dp.values, t.LAT.values]),
    }

    def fit(X, yy):
        return np.linalg.lstsq(X, yy, rcond=None)[0]

    rng = np.random.default_rng(SEED)
    sids = s.SID.unique()
    rng.shuffle(sids)
    s["fold"] = s.SID.map({sid: i % N_FOLDS for i, sid in enumerate(sids)})
    rows, cv_resid = [], {}
    sst = np.sum((y - y.mean()) ** 2)
    for name, design in MODELS.items():
        X = design(s)
        beta = fit(X, y)
        r2_in = 1 - np.sum((y - X @ beta) ** 2) / sst
        pred = np.empty_like(y)
        for k in range(N_FOLDS):
            tr, te = (s.fold != k).values, (s.fold == k).values
            pred[te] = X[te] @ fit(X[tr], y[tr])
        res = y - pred
        cv_resid[name] = res
        rows.append((name, r2_in, 1 - np.sum(res ** 2) / sst, res.std(ddof=1)))
    print("model          in-sample R2   out-of-storm R2   out-of-storm sigma (ln units)")
    for name, r2i, r2c, sg in rows:
        print(f"{name:<14}{r2i:>12.3f}{r2c:>17.3f}{sg:>20.3f}")
    best = min(r[3] for r in rows)
    sig_of = {r[0]: r[3] for r in rows}
    chosen = next(n for n in MODELS if sig_of[n] <= best + SIMPLER_WITHIN)
    print(f"\nchosen model: {chosen} (simplest within {SIMPLER_WITHIN} of the best out-of-storm sigma)")

    X = MODELS[chosen](s)
    beta = fit(X, y)
    groups = {sid: np.where(s.SID.values == sid)[0] for sid in s.SID.unique()}
    keys = list(groups)
    boot = np.empty((N_BOOT, len(beta)))
    for b in range(N_BOOT):
        pick = rng.choice(len(keys), len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in pick])
        boot[b] = fit(X[idx], y[idx])
    lo_, hi_ = np.percentile(boot, [2.5, 97.5], axis=0)
    names = {"constant": ["a"], "pressure": ["a", "b (per hPa)"],
             "pressure+lat": ["a", "b (per hPa)", "c (per deg lat)"]}[chosen]
    print("\ncoefficients (95% range from resampling storms):")
    for n, v, l, h in zip(names, beta, lo_, hi_):
        print(f"  {n:<16}{v:>9.4f}   [{l:.4f}, {h:.4f}]")
    print("  ln(Rmax_km) = " + " + ".join(
        [f"{beta[0]:.4f}"] + [f"{b:.4f}*{v}" for b, v in zip(beta[1:], ["(1010-Pc)", "lat"])]))
    res = cv_resid[chosen]
    sigma = res.std(ddof=1)
    p10, p90 = np.percentile(res, [10, 90])
    print(f"\nspread left over (out-of-storm): sigma = {sigma:.3f} in ln units")
    print(f"  1 sigma range: x{np.exp(-sigma):.2f} to x{np.exp(sigma):.2f} of the fitted radius")
    print(f"  10th-90th percentile: x{np.exp(p10):.2f} to x{np.exp(p90):.2f}")

    print("\nvalidation storms at closest approach to the point:")
    print(f"{'storm':<11}{'km':>5}{'Pc':>6}{'lat':>6}{'IBTrACS Rmax':>14}{'fitted Rmax':>13}{'fitted/IBTrACS':>16}")
    for name, yr in VALIDATION:
        t = d[(d.NAME == name) & (d.SEASON == yr)]
        if t.empty:
            continue
        t = t.loc[t.dist_km.idxmin()]
        if np.isnan(t.pc):
            print(f"{name:<11}{t.dist_km:>5.0f}   (no pressure)")
            continue
        tt = pd.DataFrame({"dp": [P_AMBIENT - t.pc], "LAT": [t.LAT]})
        fitted = float(np.exp(MODELS[chosen](tt) @ beta)[0])
        obs = f"{t.rmw_km:.0f} km" if t.rmw_km > 0 else "missing"
        ratio = f"{fitted / t.rmw_km:.2f}" if t.rmw_km > 0 else ""
        print(f"{name:<11}{t.dist_km:>5.0f}{t.pc:>6.0f}{t.LAT:>6.1f}{obs:>14}{fitted:>10.0f} km{ratio:>16}")

    out = pd.DataFrame([{"model": chosen, "n_points": len(s), "n_storms": s.SID.nunique(),
                         "a": beta[0], "b_per_hPa": beta[1] if len(beta) > 1 else np.nan,
                         "c_per_deg_lat": beta[2] if len(beta) > 2 else np.nan,
                         "sigma_ln": sigma, "p10_ln": p10, "p90_ln": p90}])
    folder = site.results_dir if site else HERE / "results"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "radius_fit.csv"
    out.to_csv(path, index=False)
    print(f"\nsaved {path.relative_to(HERE)}")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--site", default=None, help="site label in sites.json (A, B, ...)")
    ap = argparse.ArgumentParser(description="Typhoon wind field for any site")
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("list", parents=[common], help="storms that pass near the site point")
    a.add_argument("--radius", type=float, default=370.0, help="km from the point (default 370 = 200 nautical miles)")
    f = sub.add_parser("field", parents=[common], help="wind field at the buoys against the buoys")
    f.add_argument("--select", type=float, default=200.0, help="storms within this many km of a buoy (default 200)")
    f.add_argument("--window", type=int, default=48, help="hours either side of the closest approach (default 48)")
    f.add_argument("--storms", default=None, help="NAME:YEAR,NAME:YEAR to use a fixed list instead")
    f.add_argument("--height-factor", type=float, default=HEIGHT_FACTOR,
                   help="multiply the buoy wind and gust by this (sensor height to 10 m; 1.0 = raw buoy)")
    sub.add_parser("radius", parents=[common], help="fit of the radius of maximum wind")
    args = ap.parse_args()
    {"list": run_list, "field": run_field, "radius": run_radius}[args.mode](args)


if __name__ == "__main__":
    main()
