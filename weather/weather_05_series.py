"""Build the hourly weather series of a site from its ERA5 point files.

Replaces weather_01_load.py and weather_05_levels.py (which were tied to one port).

For the site given by --site (label in sites.json) it
  1. opens the site's two ERA5 files (surface and wave; see weather_sites.py for the paths),
  2. takes the grid point of the site (wind 0.25 deg grid, waves 0.5 deg grid; exact match required),
  3. builds the hourly series  wind (kt) = hypot(u10, v10) x 1.94384,  gust (kt) = fg10 x 1.94384,
     hs (m) = swh,  UTC, for --start to --end (default 2000-2025),
  4. adds the other ERA5 variables that are in the files (unless --core-only), in these units:
     t2m, sst (degC), msl, sp (hPa), blh (m), tp (mm per hour), mwp (s), mwd (deg),
  5. drops hours where wind, gust or hs is missing and reports how many were lost and why
     (the extra variables are only counted: sst is empty over land cells, for example),
  6. writes the site's series file (site.series_csv; the first columns are wind, gust, hs, then the
     extras; index = time). The other scripts pick the columns they need by name.

It also prints a short quality report: hours kept against the hours expected, gaps, value ranges,
and the share of hours and events per year at each weather level (levels from weather_config.py,
so the report follows whatever levels the twin uses).

Run from the weather folder (nothing is changed unless the series file is written):
    python weather_05_series.py --site B
    python weather_05_series.py --site all
    python weather_05_series.py --site A --compare weather_busan.csv     # check against an older series
    python weather_05_series.py --site A --start 1950 --end 2025 --out data/A_long/weather_1950.csv

An existing series file is never overwritten unless --force is given.
Note: 29 Feb is NOT dropped here (the generator drops it when it builds its 8760-hour years).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import weather_config as cfg
import weather_sites as ws

HERE = Path(__file__).parent
KT = 1.94384
CORE = ["wind", "gust", "hs"]

# extra ERA5 variables: name -> (function to the unit we store, unit). Only those present in the files are used.
EXTRA_SFC = {"t2m": (lambda x: x - 273.15, "degC"), "msl": (lambda x: x / 100, "hPa"),
             "sst": (lambda x: x - 273.15, "degC"), "sp": (lambda x: x / 100, "hPa"),
             "blh": (lambda x: x, "m"), "tp": (lambda x: x * 1000, "mm/h")}
EXTRA_WAV = {"mwp": (lambda x: x, "s"), "mwd": (lambda x: x, "deg")}


def P(x):
    p = Path(x)
    return p if p.is_absolute() else HERE / p


def events(flag):
    """(events per year, mean duration in hours) of runs of True."""
    a = flag.astype(int)
    s = np.flatnonzero(np.diff(np.r_[0, a]) == 1)
    e = np.flatnonzero(np.diff(np.r_[a, 0]) == -1)
    d = e - s + 1
    return round(len(d) / (len(a) / 8766), 1), (round(float(d.mean()), 1) if len(d) else 0)


def open_point(path, lat, lon, variables, what):
    """Open an ERA5 file and take the grid point of the site. Exact match (to 0.01 deg) required."""
    ds = xr.open_dataset(path, engine="h5netcdf")
    missing = [v for v in variables if v not in ds]
    if missing:
        raise SystemExit(f"{what} file {path.name}: variables {missing} not found; it has {list(ds.data_vars)}")
    tname = "valid_time" if "valid_time" in ds.coords else "time"
    if tname not in ds.coords or "latitude" not in ds.coords or "longitude" not in ds.coords:
        raise SystemExit(f"{what} file {path.name}: expected coordinates valid_time/latitude/longitude, "
                         f"found {list(ds.coords)}")
    try:
        pt = ds.sel(latitude=lat, longitude=lon, method="nearest", tolerance=0.01)
    except KeyError:
        raise SystemExit(f"{what} file {path.name}: no grid point at {lat}, {lon}.\n"
                         f"  latitudes {list(map(float, ds.latitude.values))}\n"
                         f"  longitudes {list(map(float, ds.longitude.values))}")
    return pt, tname


def build(site, start, end, extras=True):
    for f in (site.sfc_file, site.wav_file):
        if not f.exists():
            raise SystemExit(f"{f} not found (run python weather_sites.py to see what is missing)")
    sfc, ts = open_point(site.sfc_file, site.lat, site.lon, ("u10", "v10", "fg10"), "surface")
    wav, tw = open_point(site.wav_file, site.lat, site.lon, ("swh",), "wave")
    print(f"Site {site.label}: ERA5 point {site.lat}, {site.lon}   (private)")
    print(f"  surface grid point {float(sfc.latitude)}, {float(sfc.longitude)}   "
          f"{pd.to_datetime(sfc[ts].values[0]):%Y-%m-%d} to {pd.to_datetime(sfc[ts].values[-1]):%Y-%m-%d}")
    print(f"  wave    grid point {float(wav.latitude)}, {float(wav.longitude)}   "
          f"{pd.to_datetime(wav[tw].values[0]):%Y-%m-%d} to {pd.to_datetime(wav[tw].values[-1]):%Y-%m-%d}")

    df = pd.DataFrame({
        "wind": np.hypot(sfc.u10, sfc.v10).values * KT,
        "gust": sfc.fg10.values * KT,
    }, index=pd.to_datetime(sfc[ts].values))
    df["hs"] = pd.Series(wav.swh.values, index=pd.to_datetime(wav[tw].values))
    units = {"wind": "kt", "gust": "kt", "hs": "m"}
    if extras:
        for pt, tn, table in ((sfc, ts, EXTRA_SFC), (wav, tw, EXTRA_WAV)):
            for name, (f, u) in table.items():
                if name in pt:
                    df[name] = pd.Series(f(pt[name].values), index=pd.to_datetime(pt[tn].values))
                    units[name] = u
    df = df[str(start):str(end)]

    expected = len(pd.date_range(f"{start}-01-01", f"{end}-12-31 23:00", freq="h"))
    nan = {c: int(df[c].isna().sum()) for c in df.columns}
    dup = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated()].dropna(subset=CORE)
    gaps = int((df.index.to_series().diff().dropna() != pd.Timedelta(hours=1)).sum())

    print(f"\nHours {start}-{end}: expected {expected}, kept {len(df)} ({100 * len(df) / expected:.2f}%)")
    print(f"  missing values dropped: wind {nan['wind']}, gust {nan['gust']}, hs {nan['hs']};  "
          f"duplicate times {dup};  gaps in the kept series {gaps}")
    if len(df) < 0.99 * expected:
        print("  WARNING: more than 1% of the hours are missing. For waves this usually means the point is "
              "a land cell in the 0.5 deg wave grid; check the site's ERA5 point.")
    print("\n            min    mean     max")
    for c in df.columns:
        extra = f"   (empty hours: {nan[c]})" if c not in CORE and nan[c] else ""
        print(f"  {c:5s} {df[c].min():7.2f} {df[c].mean():7.2f} {df[c].max():7.2f}  {units[c]}{extra}")
    print(f"  hours with gust below wind: {int((df.gust < df.wind).sum())}")

    lv = cfg.to_level(df.wind.values, df.gust.values, df.hs.values)
    print("\n% of hours at level 0/1/2/3:", np.round(np.bincount(lv, minlength=4) / len(lv) * 100, 2))
    print("levels (kt, kt, m):", cfg.WIND, cfg.GUST, cfg.HS)
    print("events per year, mean duration (h)")
    for k in (1, 2, 3):
        print(f"  level >= {k}: {events(lv >= k)}")
    return df


def compare(df, path):
    other = pd.read_csv(P(path), index_col=0, parse_dates=True)
    common = df.index.intersection(other.index)
    print(f"\nComparison with {path}:")
    print(f"  hours here {len(df)}, there {len(other)}, in both {len(common)}, "
          f"only here {len(df.index.difference(other.index))}, only there {len(other.index.difference(df.index))}")
    cols = [c for c in CORE if c in other.columns]
    a, b = df.loc[common, cols], other.loc[common, cols]
    d = (a - b).abs()
    for c in cols:
        print(f"  {c:5s} max |difference| {d[c].max():.6f}")
    print(f"  hours differing by more than 1e-4: {int((d > 1e-4).any(axis=1).sum())}")


def main():
    ap = argparse.ArgumentParser(description="Build the hourly weather series of a site from ERA5")
    ap.add_argument("--site", required=True, help="site label in sites.json, or 'all'")
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--out", default=None, help="output file (default: the site's series file)")
    ap.add_argument("--compare", default=None, help="older series file to compare with (one site only)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing series file")
    ap.add_argument("--core-only", action="store_true", help="write only wind, gust, hs (no extra ERA5 variables)")
    args = ap.parse_args()

    labels = list(json.loads((HERE / "sites.json").read_text())["sites"]) if args.site == "all" else [args.site]
    if args.site == "all" and (args.out or args.compare):
        raise SystemExit("--out and --compare need a single site")
    for lb in labels:
        site = ws.load_site(lb)
        df = build(site, args.start, args.end, extras=not args.core_only)
        if args.compare:
            compare(df, args.compare)
        out = P(args.out) if args.out else site.series_csv
        if out.exists() and not args.force:
            print(f"\n{out.relative_to(HERE)} exists; not overwritten (use --force).\n")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out)
        print(f"\nSaved {out.relative_to(HERE)}  ({len(df)} hours)\n")


if __name__ == "__main__":
    main()
