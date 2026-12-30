"""Made-up ERA5 files for testing: smooth random weather, stronger in winter, plus a bump at the real typhoon dates.
The numbers mean nothing. Usage: python make_test_data.py OUT_FOLDER IBTRACS_CSV
Writes era5_sfc.nc, era5_wav.nc (need h5py) and weather.csv, the hourly series the model makes from them."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

out, tracks = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
LAT, LON = 25.0, 123.0                                        # the open-sea demo cell of the README
t = pd.date_range("2000-01-01", "2025-12-31 23:00", freq="h")
rng = np.random.default_rng(0)


def smooth(n, a):
    from scipy.signal import lfilter
    return lfilter([np.sqrt(1 - a * a)], [1, -a], rng.standard_normal(n))


season = 1 + 0.3 * np.cos(2 * np.pi * (t.dayofyear.values - 15) / 365.25)
u, v = 4.5 * season * smooth(len(t), .97), 4.5 * season * smooth(len(t), .97)
d = pd.read_csv(tracks, usecols=["SID", "ISO_TIME", "LAT", "LON"], skiprows=[1], low_memory=False)
d["ISO_TIME"] = pd.to_datetime(d.ISO_TIME)
d = d[d.ISO_TIME >= "2000-01-01"]
d["km"] = np.hypot((d.LAT - LAT) * 111, (d.LON - LON) * 111 * np.cos(np.radians(LAT)))
near = d.loc[d.groupby("SID").km.idxmin()]
near = near[near.km < 370]
bump = np.zeros(len(t))
for r in near.itertuples():
    k = (t - r.ISO_TIME).total_seconds().values / 3600
    bump += (22 * np.exp(-r.km / 250)) * np.exp(-(k / 14) ** 2)
ang = np.arctan2(v, u)
u, v = u + bump * np.cos(ang), v + bump * np.sin(ang)
w = np.hypot(u, v)
gust = w * 1.35 + 1
hs = 0.4 + pd.Series(w ** 1.6 * 0.035).ewm(span=8).mean().values


pd.DataFrame(dict(wind=w * 1.94384, gust=gust * 1.94384, hs=hs), index=t).to_csv(out / "weather.csv")


def save(path, lats, lons, data):
    j, i = lats.index(LAT), lons.index(LON)
    ds = {}
    for name, x in data.items():
        a = np.full((len(t), len(lats), len(lons)), np.nan, dtype=np.float32)
        a[:, j, i] = x
        ds[name] = (("valid_time", "latitude", "longitude"), a)
    xr.Dataset(ds, coords=dict(valid_time=t, latitude=lats, longitude=lons)).to_netcdf(path, engine="h5netcdf")


if "--csv-only" in sys.argv:
    sys.exit()
save(out / "era5_sfc.nc", [25.25, 25.0], [123.0, 123.25], dict(u10=u, v10=v, fg10=gust))
save(out / "era5_wav.nc", [25.5, 25.0], [123.0, 123.5], dict(swh=hs))
print("ok", len(near), "storms near; strongest wind", round(float(w.max() * 1.94384), 1), "kt")
