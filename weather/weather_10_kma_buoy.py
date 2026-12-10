"""Download KMA marine weather buoy data through the KMA API Hub (kma_buoy2.php, period query).

One station, one or more years. For every month the raw text answer is saved first (nothing is
lost if parsing changes later), then a cleaned CSV per year is written.

Usage (the key is read from an environment variable and is never printed or saved):

    export KMA_AUTHKEY="your key"
    python weather_10_kma_buoy.py --stn 22104 --years 2012 --months 9        # small test
    python weather_10_kma_buoy.py --stn 22104 --years 2003 2004 2012 2016 2020 2022
    python weather_10_kma_buoy.py --stn 22104 --years 1998-2025               # everything

Re-running skips months whose raw file already exists, so an interrupted run can be repeated.
Times in the API are KST; the cleaned CSV has both time_kst and time_utc.
Output: weather/data/kma_api/raw/<stn>_<yyyymm>.txt and weather/data/kma_api/<stn>_<yyyy>.csv
"""
import argparse
import calendar
import io
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "data" / "kma_api"
BASE = "https://apihub.kma.go.kr/api/typ01/url/kma_buoy2.php"
PAUSE_S = 0.7                 # polite pause between requests
RETRIES = 5

# Column order of the response (see the header lines of the answer)
COLS = ["tm", "stn", "wd1", "ws1", "ws1_gst", "wd2", "ws2", "ws2_gst", "pa", "hm", "ta", "tw",
        "wh_max", "wh_sig", "wh_ave", "wp", "wo", "aqc", "mqc", "end"]
NUMERIC = COLS[2:17]
MISSING = -99.0               # the API marks missing values with -99


def parse_response(text):
    """Return a DataFrame from the text of one answer. Lines starting with '#' are comments.
    Raises ValueError if the answer is not a data answer (e.g. an error message)."""
    if "#START7777" not in text:
        raise ValueError("answer has no #START7777 marker (error message or empty answer)")
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 19:
            continue
        rows.append(parts[:19])
    d = pd.DataFrame(rows, columns=COLS[:19])
    if d.empty:
        return d
    d["tm"] = pd.to_datetime(d["tm"], format="%Y%m%d%H%M", errors="coerce")
    d["stn"] = pd.to_numeric(d["stn"], errors="coerce").astype("Int64")
    for c in NUMERIC:
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d.loc[d[c] <= MISSING, c] = np.nan
    return d


def url_for(key, stn, tm1, tm2):
    q = urllib.parse.urlencode({"tm1": tm1, "tm2": tm2, "stn": stn, "help": 0, "authKey": key})
    return f"{BASE}?{q}"


def fetch(key, stn, tm1, tm2):
    """Fetch one period. Error text never contains the key."""
    url = url_for(key, stn, tm1, tm2)
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = str(e).replace(key, "***")
            time.sleep(10 * attempt)
    raise RuntimeError(f"request failed after {RETRIES} tries: {last}")


def month_range(year, month):
    last = calendar.monthrange(year, month)[1]
    return f"{year}{month:02d}010000", f"{year}{month:02d}{last:02d}2359"


def parse_years(items):
    years = []
    for it in items:
        if "-" in it:
            a, b = it.split("-")
            years += list(range(int(a), int(b) + 1))
        else:
            years.append(int(it))
    return years


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stn", required=True, type=int, help="station number, e.g. 22104 (Geoje)")
    ap.add_argument("--years", required=True, nargs="+", help="years or ranges, e.g. 2012 2016 or 2013-2025")
    ap.add_argument("--months", nargs="+", type=int, default=list(range(1, 13)), help="months (default all)")
    args = ap.parse_args()

    key = os.environ.get("KMA_AUTHKEY", "").strip()
    if not key:
        sys.exit("Set the key first:  export KMA_AUTHKEY='your key'   (it is not printed or saved)")

    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    failed = []
    for year in parse_years(args.years):
        frames = []
        for month in args.months:
            raw = OUT / "raw" / f"{args.stn}_{year}{month:02d}.txt"
            if not raw.exists():
                tm1, tm2 = month_range(year, month)
                try:
                    text = fetch(key, args.stn, tm1, tm2)
                except RuntimeError as e:
                    print(f"{year}-{month:02d}: SKIPPED ({e}). Run the same command again later.")
                    failed.append(f"{year}-{month:02d}")
                    continue
                raw.write_text(text, encoding="utf-8")
                time.sleep(PAUSE_S)
            else:
                text = raw.read_text(encoding="utf-8")
            try:
                d = parse_response(text)
            except ValueError as e:
                print(f"{year}-{month:02d}: {e}. First 200 characters of the answer:\n{text[:200]!r}")
                print(f"Raw answer kept in {raw}; delete that file to retry.")
                continue
            d = d[d["stn"] == args.stn]
            print(f"{year}-{month:02d}: {len(d):5d} rows" +
                  (f", {d.tm.min()} -> {d.tm.max()}" if len(d) else ", EMPTY"))
            frames.append(d)
        if frames:
            y = pd.concat(frames, ignore_index=True)
            y = y.drop_duplicates(subset=["stn", "tm"]).sort_values("tm")
            y = y.rename(columns={"tm": "time_kst"})
            y.insert(1, "time_utc", y["time_kst"] - pd.Timedelta(hours=9))
            y = y.drop(columns=["end"], errors="ignore")
            path = OUT / f"{args.stn}_{year}.csv"
            y.to_csv(path, index=False)
            print(f"saved {path} ({len(y)} rows)")
    if failed:
        print("\nMonths NOT downloaded (server errors): " + ", ".join(failed))
        print("Run the same command again; saved months are skipped.")


if __name__ == "__main__":
    main()