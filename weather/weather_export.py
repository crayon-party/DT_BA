"""Weather feed: the output of the weather model in one clear, self-describing format that any twin can read.

Reads what weather_storms.py writes (data/<S>_long/storm_scenario<tag>_x<k>.npy and storm_log<tag>.csv) and writes,
for each scenario, into export/<site>/ :

  weather_<site><tag>_x<k>.csv.gz   hourly table, one row per hour of every synthetic year
        year       synthetic year (0, 1, 2 ...). Synthetic years have no calendar dates.
        hour       hour of the 8760-hour year, 0 = 1 January 00:00 UTC (29 February is not in the year), so seasons are kept
        wind_kt    10 m wind, knots
        gust_kt    10 m gust, knots
        hs_m       significant wave height, metres
        level      weather level 0-3 from the operating limits in weather_config.py (a twin may apply its own limits
                   to wind_kt, gust_kt and hs_m instead)
        storm_id   name of the inserted typhoon whose window (+-48 h around its closest approach) covers the hour; empty = background
  warnings_<site><tag>_x<k>.csv     one row per inserted typhoon: the advance notice a port would get
        year, storm, closest_approach_hour, warning_hour_<L>h (= closest approach minus the lead time L; negative = before
        the start of that year), what follows (peak_wind_kt, peak_gust_kt, peak_hs_m inside the window, max_level,
        first_hour_level2 / first_hour_level3, empty if never reached) and how the storm was changed
        (time_shift_days, track_shift_east_km, track_shift_north_km).
        Assumption: a perfect forecast of the storm that follows. Forecast error is a separate sensitivity.
  weather_<site><tag>_x<k>.json     metadata: units, the operating limits used, scenario settings, data sources, assumptions

Real years in the same layout (no storm_id, no warnings; year = calendar year):
  weather_<site>_real_<split>.csv.gz and .json

Run from the weather folder (new files only; nothing existing is changed or overwritten unless --force):
    python weather_export.py --site A --tag v4                                # intensity 1.0, all years
    python weather_export.py --site A --tag v4 --intensity 1,1.1,1.2
    python weather_export.py --site A --tag v4 --years 100 --lead 24,12,48
    python weather_export.py --site A --real test                             # 2022-2025 in the same layout
"""
import argparse
import datetime
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

import weather_config as cfg
import weather_sites as ws

HERE = Path(__file__).parent
HOURS = 8760
CHUNK_YEARS = 50            # years written at a time (keeps memory small)
FORMAT = "weather feed v1"

COLUMNS = {
    "year": "synthetic year index (real years: calendar year)",
    "hour": "hour of the 8760-hour year, 0 = 1 Jan 00:00 UTC; 29 Feb not included",
    "wind_kt": "10 m wind, knots (ERA5 instantaneous wind, storm-modified inside inserted storm windows)",
    "gust_kt": "10 m gust, knots",
    "hs_m": "significant wave height, m",
    "level": "weather level 0-3: level k if wind >= wind_kt[k-1] or gust >= gust_kt[k-1] or hs >= hs_m[k-1]; null = criterion off",
    "storm_id": "inserted typhoon covering this hour (+-window around its closest approach); empty = background",
}
SOURCES = {
    "weather": "ERA5 hourly single levels (Copernicus CDS), grid point of the site; 7-day block bootstrap of the training years",
    "storms": "IBTrACS v04r01 West Pacific (NOAA NCEI); Holland wind field (weather_typhoon.py); insertion by weather_storms.py",
}


def limits():
    def clean(xs):
        return [None if np.isinf(x) else float(x) for x in xs]
    return {"wind_kt": clean(cfg.WIND), "gust_kt": clean(cfg.GUST), "hs_m": clean(cfg.HS)}


def rounded(blk):
    """Values as written to the file (wind and gust 0.1 kt, Hs 0.01 m); levels are computed from these, so a twin that
    recomputes them from the file gets the same levels."""
    blk = np.asarray(blk, dtype=float)
    return blk[..., 0].round(1), blk[..., 1].round(1), blk[..., 2].round(2)


def storm_labels(log, n_years, window_h):
    """Object array (years, 8760): the storm name inside each inserted storm window, '' elsewhere.
    Later storms overwrite earlier ones, as in weather_storms.py."""
    lab = np.full((n_years, HOURS), "", dtype=object)
    off = np.arange(-window_h, window_h + 1)
    for r in log.itertuples():
        idx = int(r.hour_of_year) + off
        idx = idx[(idx >= 0) & (idx < HOURS)]
        lab[int(r.year), idx] = r.storm
    return lab


def write_table(path, arr, years, labels, plain):
    """arr (n, 8760, 3) wind, gust, Hs; years (n,) labels for the year column; labels (n, 8760) or None."""
    opener = open if plain else gzip.open
    n = arr.shape[0]
    with opener(path, "wt", newline="") as f:
        for a in range(0, n, CHUNK_YEARS):
            b = min(n, a + CHUNK_YEARS)
            w, g, h = rounded(arr[a:b])
            lv = cfg.to_level(w, g, h)
            df = pd.DataFrame({
                "year": np.repeat(years[a:b], HOURS),
                "hour": np.tile(np.arange(HOURS), b - a),
                "wind_kt": w.ravel(),
                "gust_kt": g.ravel(),
                "hs_m": h.ravel(),
                "level": lv.ravel(),
                "storm_id": labels[a:b].ravel() if labels is not None else "",
            })
            df.to_csv(f, index=False, header=(a == 0))


def warnings_table(arr, log, window_h, leads):
    off = np.arange(-window_h, window_h + 1)
    rows = []
    for r in log.itertuples():
        h0 = int(r.hour_of_year)
        idx = h0 + off
        idx = idx[(idx >= 0) & (idx < HOURS)]
        w, g, h = rounded(arr[int(r.year), idx])
        lv = cfg.to_level(w, g, h)
        row = {"year": int(r.year), "storm": r.storm, "closest_approach_hour": h0}
        for L in leads:
            row[f"warning_hour_{L}h"] = h0 - L
        row.update(peak_wind_kt=float(w.max()), peak_gust_kt=float(g.max()),
                   peak_hs_m=float(h.max()), max_level=int(lv.max()),
                   first_hour_level2=int(idx[np.argmax(lv >= 2)]) if (lv >= 2).any() else None,
                   first_hour_level3=int(idx[np.argmax(lv >= 3)]) if (lv >= 3).any() else None,
                   time_shift_days=int(r.time_shift_days), track_shift_east_km=float(r.track_shift_east_km),
                   track_shift_north_km=float(r.track_shift_north_km))
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in ("first_hour_level2", "first_hour_level3"):
        df[c] = df[c].astype("Int64")
    return df


def run_notes(site, tag):
    """The settings lines of the storm check (background, storms, modelled change), if the file is there."""
    p = site.results_dir / f"storm_check{tag}.txt"
    if not p.exists():
        return []
    keep, on = [], False
    for line in p.read_text().splitlines():
        if line.startswith("Background:"):
            on = True
        if line.startswith("Columns:"):
            break
        if on and line.strip() and not line.strip().startswith("computing"):      # skip progress lines
            keep.append(line.strip())
    return keep


def write_meta(path, site, kind, files, n_years, years_range, scenario, notes, warn_leads=None, window_h=None):
    meta = {
        "format": FORMAT,
        "created": datetime.date.today().isoformat(),
        "site": site.label,
        "site_description": site.description,
        "kind": kind,
        "splits": {"train": list(site.train), "valid": list(site.valid), "test": list(site.test)},
        "years": n_years,
        "year_index": years_range,
        "hours_per_year": HOURS,
        "time_base": "UTC; hour 0 = 1 January 00:00; 29 February dropped",
        "files": files,
        "columns": COLUMNS,
        "operating_limits": limits(),
        "level_rule": COLUMNS["level"],
        "data_sources": SOURCES,
    }
    if scenario:
        meta["scenario"] = scenario
        meta["storm_window_hours"] = window_h
        meta["generator_settings"] = notes
        meta["warnings"] = {
            "lead_hours": warn_leads,
            "main_lead_hours": warn_leads[0],
            "assumption": "perfect forecast of the storm that follows; peaks are taken from this scenario's storm window",
            "negative_warning_hour": "the warning would fall before the start of that synthetic year",
        }
    path.write_text(json.dumps(meta, indent=2))


def target_check(paths, force):
    clash = [p for p in paths if p.exists()]
    if clash and not force:
        raise SystemExit("exists, not overwritten (use --force): " + ", ".join(p.name for p in clash))


def export_synthetic(site, args, k, out_dir):
    tag = f"_{args.tag}" if args.tag else ""
    npy = site.data_dir / f"storm_scenario{tag}_x{k:g}.npy"
    logf = site.data_dir / f"storm_log{tag}.csv"
    if not npy.exists():
        print(f"skip intensity {k:g}: {npy.relative_to(HERE)} not found")
        return
    if not logf.exists():
        raise SystemExit(f"{logf.relative_to(HERE)} not found")
    flat = np.load(npy, mmap_mode="r")
    if flat.ndim != 2 or flat.shape[1] != 3 or flat.shape[0] % HOURS:
        raise SystemExit(f"{npy.name}: expected shape (years*{HOURS}, 3), got {flat.shape}")
    n = min(args.years or flat.shape[0] // HOURS, flat.shape[0] // HOURS)
    arr = flat[:n * HOURS].reshape(n, HOURS, 3)
    log = pd.read_csv(logf)
    log = log[log.year < n].reset_index(drop=True)
    leads = [int(x) for x in str(args.lead).split(",")]
    base = f"{site.label}{tag}_x{k:g}"
    table = out_dir / (f"weather_{base}" + (".csv" if args.plain else ".csv.gz"))
    warn = out_dir / f"warnings_{base}.csv"
    meta = out_dir / f"weather_{base}.json"
    target_check([table, warn, meta], args.force)
    write_table(table, arr, np.arange(n), storm_labels(log, n, args.window), args.plain)
    warnings_table(arr, log, args.window, leads).to_csv(warn, index=False)
    write_meta(meta, site, "synthetic", {"weather": table.name, "warnings": warn.name}, n, [0, n - 1],
               {"tag": args.tag, "intensity": float(k), "source_file": npy.name, "storm_log": logf.name,
                "storms_inserted": int(len(log))},
               run_notes(site, tag), leads, args.window)
    print(f"x{k:g}: {n} years, {len(log)} storms -> {table.relative_to(HERE)} ({table.stat().st_size / 1e6:.0f} MB), "
          f"{warn.name}, {meta.name}")


def export_real(site, args, out_dir):
    y0, y1 = {"train": site.train, "valid": site.valid, "test": site.test}[args.real]
    series = site.series_csv
    df = pd.read_csv(series, index_col=0, parse_dates=True)[["wind", "gust", "hs"]]
    d = df[str(y0):str(y1)]
    d = d[~((d.index.month == 2) & (d.index.day == 29))]
    arr = d.values.reshape(y1 - y0 + 1, HOURS, 3)
    base = f"{site.label}_real_{args.real}"
    table = out_dir / (f"weather_{base}" + (".csv" if args.plain else ".csv.gz"))
    meta = out_dir / f"weather_{base}.json"
    target_check([table, meta], args.force)
    write_table(table, arr, np.arange(y0, y1 + 1), None, args.plain)
    write_meta(meta, site, f"real ({args.real} years, ERA5)", {"weather": table.name}, int(arr.shape[0]), [y0, y1],
               None, [])
    print(f"real {args.real}: {y0}-{y1} -> {table.relative_to(HERE)} ({table.stat().st_size / 1e6:.0f} MB), {meta.name}")


def main():
    ap = argparse.ArgumentParser(description="Weather feed for a twin: hourly table, warnings and metadata",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--site", required=True, help="site label in sites.json")
    ap.add_argument("--tag", default="", help="tag of the storm scenario files (as in weather_storms.py --tag; no underscore)")
    ap.add_argument("--intensity", default="1", help="comma-separated intensity multipliers whose files exist (default 1)")
    ap.add_argument("--years", type=int, default=None, help="export only the first N synthetic years (default all)")
    ap.add_argument("--window", type=int, default=48, help="hours either side of a storm's closest approach (the storm run's --window)")
    ap.add_argument("--lead", default="24,12,48", help="warning lead times in hours; the first is the main case")
    ap.add_argument("--real", choices=("train", "valid", "test"), default=None, help="export these real years instead")
    ap.add_argument("--out", default=None, help="output folder (default export/<site>)")
    ap.add_argument("--plain", action="store_true", help="write .csv instead of .csv.gz")
    ap.add_argument("--force", action="store_true", help="overwrite existing export files")
    args = ap.parse_args()

    site = ws.load_site(args.site)
    out_dir = Path(args.out) if args.out else HERE / "export" / site.label
    if not out_dir.is_absolute():
        out_dir = HERE / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.real:
        export_real(site, args, out_dir)
    else:
        for k in [float(x) for x in str(args.intensity).split(",")]:
            export_synthetic(site, args, k, out_dir)


if __name__ == "__main__":
    main()
