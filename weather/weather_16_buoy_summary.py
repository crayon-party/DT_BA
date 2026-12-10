"""Buoy summary: data coverage and distance to each site, in one table per site.

For every buoy in data/kma_api it counts, per year, the hours with usable data after quality control
(valid wind AND gust, and valid wave height). If sites.json and buoy_stations.csv are present it also
computes the distance (km, great-circle) from each buoy to each site's ERA5 point and prints one table
per site: the assigned buoys, then the buoys not assigned to any site (held out), each with its
nearest site.

Run from the weather folder (nothing is downloaded or changed):
    python weather_16_buoy_summary.py
    python weather_16_buoy_summary.py --stn 22104,22189

Writes (PRIVATE: station numbers and real positions behind them):
    results/buoy_coverage.csv   station x year, % of hours with wind+gust and with waves
    results/buoy_summary.csv    one row per buoy and site: distance, first year, coverage
Quality control is the same as the other buoy scripts (weather_tools.load_buoy). Some buoy positions
are approximate (note column in buoy_stations.csv), so distances are +-15 km for those.
"""
import argparse
import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd

import weather_tools as wt

HERE = Path(__file__).parent


def km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


ap = argparse.ArgumentParser()
ap.add_argument("--stn", default=None, help="comma-separated stations (default: all in data/kma_api)")
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results")
ap.add_argument("--min-share", type=float, default=50.0, help="share of hours that counts as 'has data' (%)")
args = ap.parse_args()

data_dir = HERE / args.data
if args.stn:
    stns = [s.strip() for s in args.stn.split(",")]
else:
    stns = sorted({Path(f).name.split("_")[0] for f in glob.glob(str(data_dir / "kma_api" / "*_*.csv"))})

# ---- buoy names and positions (optional)
names, pos = {}, {}
if (HERE / "buoy_stations.csv").exists():
    bs = pd.read_csv(HERE / "buoy_stations.csv", dtype={"station": str})
    names = dict(zip(bs.station, bs.name_en))
    for r in bs.itertuples():
        if pd.notna(r.lat) and pd.notna(r.lon):
            pos[r.station] = (float(r.lat), float(r.lon), "approx" in str(r.note))

# ---- coverage per buoy and year
yrs = range(2000, 2026)
rows, stat = [], {}
for stn in stns:
    try:
        b = wt.load_buoy(stn, data_dir)
    except SystemExit:
        print(f"{stn}: no files")
        continue
    b = b[~b.index.duplicated()]
    wg = b.w.notna() & b.g.notna()
    hs = b.hs.notna()
    rec = {}
    for y in yrs:
        hours = 8784 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 8760
        m = b.index.year == y
        rec[y] = dict(station=stn, year=y,
                      wind_gust_pct=100 * wg[m].sum() / hours,
                      waves_pct=100 * hs[m].sum() / hours)
        rows.append(rec[y])
    ok = [y for y in yrs if rec[y]["wind_gust_pct"] >= args.min_share]
    first = ok[0] if ok else None
    t = [rec[y] for y in (2022, 2023, 2024, 2025)]
    stat[stn] = dict(
        first=first,
        since=np.mean([rec[y]["wind_gust_pct"] for y in yrs if y >= first]) if first else np.nan,
        wg=np.mean([r["wind_gust_pct"] for r in t]),
        waves=np.mean([r["waves_pct"] for r in t]))

out = HERE / args.out
out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / "buoy_coverage.csv", index=False)

# ---- tables
HDR = f"  {'station':8s} {'name':11s} {'dist km':>8s} {'first yr':>8s} {'w+g since':>9s} {'w+g 22-25':>9s} {'waves 22-25':>11s}"


def line(stn, d, tag=""):
    s = stat[stn]
    dist = f"{d:6.0f}{'*' if pos.get(stn, (0, 0, False))[2] else ' '}" if d is not None else "     -"
    return (f"  {stn:8s} {names.get(stn, ''):11s} {dist:>8s} {str(s['first']):>8s} "
            f"{s['since']:9.1f} {s['wg']:9.1f} {s['waves']:11.1f} {tag}")


sites = []
if (HERE / "sites.json").exists() and pos:
    import weather_sites as ws
    labels = list(ws.json.loads((HERE / "sites.json").read_text())["sites"])
    sites = [ws.load_site(lb) for lb in labels]

if not sites:
    print(f"  {'station':8s} {'name':11s} {'first yr':>8s} {'w+g since':>9s} {'w+g 22-25':>9s} {'waves 22-25':>11s}")
    for stn in stat:
        s = stat[stn]
        print(f"  {stn:8s} {names.get(stn, ''):11s} {str(s['first']):>8s} {s['since']:9.1f} {s['wg']:9.1f} {s['waves']:11.1f}")
else:
    summ = []
    assigned_any = set()
    for site in sites:
        print(f"Site {site.label}   {site.description}")
        print(HDR)
        dist = {b: km(site.lat, site.lon, pos[b][0], pos[b][1]) for b in stat if b in pos}
        for b in sorted((b for b in site.buoy_ids if b in stat), key=lambda x: dist.get(x, 1e9)):
            print(line(b, dist.get(b)))
            assigned_any.add(b)
            summ.append(dict(site=site.label, station=b, name=names.get(b, ""), assigned=1,
                             distance_km=round(dist.get(b, np.nan), 1),
                             position_approx=int(pos.get(b, (0, 0, False))[2]),
                             first_year=stat[b]["first"], wg_since_first=round(stat[b]["since"], 1),
                             wg_2022_25=round(stat[b]["wg"], 1), waves_2022_25=round(stat[b]["waves"], 1)))
        print()
    held = [b for b in stat if b not in assigned_any]
    if held:
        print("Held out (not assigned to any site), with nearest site")
        print(HDR)
        for b in held:
            if b in pos:
                dd = {s.label: km(s.lat, s.lon, pos[b][0], pos[b][1]) for s in sites}
                near = min(dd, key=dd.get)
                print(line(b, dd[near], f"nearest: {near}"))
                summ.append(dict(site=near, station=b, name=names.get(b, ""), assigned=0,
                                 distance_km=round(dd[near], 1), position_approx=int(pos[b][2]),
                                 first_year=stat[b]["first"], wg_since_first=round(stat[b]["since"], 1),
                                 wg_2022_25=round(stat[b]["wg"], 1), waves_2022_25=round(stat[b]["waves"], 1)))
            else:
                print(line(b, None, "no position"))
    print("\n* = approximate buoy position (+-15 km)")
    pd.DataFrame(summ).to_csv(out / "buoy_summary.csv", index=False)
    print(f"Saved {args.out}/buoy_summary.csv  (private)")

print(f"Saved {args.out}/buoy_coverage.csv")
