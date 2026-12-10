"""Shared helpers for the weather scripts: buoy loading with quality control, and spell tools.

Nothing here is specific to one site. Import it from the scripts in the same folder.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

KT = 1.94384            # m/s to kt


def load_buoy(stn, data_dir, height_factor=1.0, gust_window=60):
    """Hourly (:00) KMA buoy data after quality control. Columns: w, g (kt), hs (m).

    Same checks as weather_11_buoy_check.py: AQC flags (15-digit strings only), physical ranges,
    the two wind sensors must agree, gust is not below mean wind. height_factor multiplies wind
    and gust (1.0 = raw buoy; 1.10 would be a sensor-height-to-10 m assumption).

    gust_window (minutes): the gust at each hour is the highest buoy gust reading in the window
    ending at that hour (default 60 = the :30 and :00 readings). ERA5 gust is the highest gust of
    the previous hour, so a single :00 reading is not the same quantity. gust_window=0 gives the
    old behaviour (the :00 reading only). Wind and waves always use the :00 row.
    """
    files = sorted(glob.glob(str(Path(data_dir) / "kma_api" / f"{stn}_*.csv")))
    if not files:
        raise SystemExit(f"No files for station {stn} in {data_dir}/kma_api/")
    parts = [pd.read_csv(f, parse_dates=["time_kst", "time_utc"], dtype={"aqc": str, "mqc": str})
             for f in files]
    b = (pd.concat([p for p in parts if len(p)])
           .drop_duplicates("time_utc").set_index("time_utc").sort_index())

    def flag(s, j):
        return s.apply(lambda x: (len(x) == 15 and x.isdigit() and x[j] != "0"))

    # quality control on every reading (:00, :30 ...), so the gust window can use all of them
    aqc = b.aqc.astype(str)
    ws1, ws2 = b.ws1.where(~flag(aqc, 1)), b.ws2.where(~flag(aqc, 4))
    g1, g2 = b.ws1_gst.where(~flag(aqc, 2)), b.ws2_gst.where(~flag(aqc, 5))
    for s in (ws1, ws2):
        s[(s < 0) | (s > 60)] = np.nan
    for s in (g1, g2):
        s[(s < 0) | (s > 80)] = np.nan
    mean = (ws1 + ws2) / 2
    bad = (ws1 - ws2).abs() > np.maximum(4, 0.4 * mean)
    w = ((ws1 + ws2) / 2).where(~bad) * KT
    w = w.fillna(ws1 * KT).fillna(ws2 * KT)
    g = ((g1 + g2) / 2) * KT
    if gust_window and gust_window > 0:
        g = g.rolling(f"{int(gust_window)}min", closed="right").max()   # highest gust in (h-window, h]
    hs = b.wh_sig.where((b.wh_sig >= 0) & (b.wh_sig < 20))
    on = b.index.minute == 0
    w, g, hs = w[on], g[on], hs[on]
    g = g.where(g >= 0.95 * w)
    return pd.DataFrame({"w": w * height_factor, "g": g * height_factor, "hs": hs})


def load_buoy_extra(stn, data_dir):
    """Hourly (:00) KMA buoy fields other than wind, after quality control (AQC flags, physical ranges).
    Columns: pa (hPa), ta (degC air), tw (degC water), wp (s wave period), wo (deg wave direction),
    wh_max (m, highest single wave), wh_sig (m, significant height). The -99 missing code becomes NaN.
    """
    files = sorted(glob.glob(str(Path(data_dir) / "kma_api" / f"{stn}_*.csv")))
    if not files:
        raise SystemExit(f"No files for station {stn} in {data_dir}/kma_api/")
    parts = [pd.read_csv(f, parse_dates=["time_kst", "time_utc"], dtype={"aqc": str, "mqc": str})
             for f in files]
    b = (pd.concat([p for p in parts if len(p)])
           .drop_duplicates("time_utc").set_index("time_utc").sort_index())
    b = b[b.index.minute == 0]
    aqc = b.aqc.astype(str)
    # position of each field in the 15-digit quality string (same order as the columns of the file)
    pos = {"pa": 6, "ta": 8, "tw": 9, "wh_max": 10, "wh_sig": 11, "wp": 13, "wo": 14}
    lim = {"pa": (930, 1060), "ta": (-30, 45), "tw": (-2, 35), "wh_max": (0, 30), "wh_sig": (0, 20),
           "wp": (0, 25), "wo": (0, 360)}
    out = {}
    for c, j in pos.items():
        bad = aqc.apply(lambda x: (len(x) == 15 and x.isdigit() and x[j] != "0"))
        s = b[c].where(~bad)
        lo, hi = lim[c]
        s = s.where((s >= lo) & (s <= hi))
        if c == "pa":
            # an isolated one-hour spike (more than 20 hPa away from both neighbours, same direction) is a sensor
            # glitch, not weather; a typhoon centre changes over several hours, so it is kept
            prev, nxt = s - s.shift(1), s - s.shift(-1)
            s = s.where(~(((prev > 20) & (nxt > 20)) | ((prev < -20) & (nxt < -20))))
        out[c] = s
    return pd.DataFrame(out)


def segments(index):
    """Id of each stretch of consecutive hours (changes wherever there is a gap)."""
    return (pd.Series(index).diff() != pd.Timedelta(hours=1)).cumsum().values


def debounce(flag, seg, gap=0, min_len=1):
    """Join runs separated by <= gap hours, then drop runs shorter than min_len hours.
    Never bridges a data gap (seg changes)."""
    a = flag.copy()
    if gap > 0:
        d = np.diff(np.r_[0, a.astype(int), 0])
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for i in range(1, len(s)):
            if s[i] - e[i - 1] <= gap and seg[e[i - 1] - 1] == seg[s[i]]:
                a[e[i - 1]:s[i]] = True
    if min_len > 1:
        d = np.diff(np.r_[0, a.astype(int), 0])
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for i, j in zip(s, e):
            if j - i < min_len:
                a[i:j] = False
    return a


def spell_runs(flag, seg):
    """(start, end) of runs of True that do not touch the edge of a valid stretch."""
    a = flag.astype(int)
    d = np.diff(np.r_[0, a, 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return [(i, j) for i, j in zip(s, e)
            if i > 0 and j < len(a) - 1 and seg[i - 1] == seg[i] and seg[j + 1] == seg[j]]
