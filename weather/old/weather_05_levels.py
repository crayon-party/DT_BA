import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

HERE = Path(__file__).parent
KT = 1.94384

f_sfc = HERE / "data" / "reanalysis-era5-single-levels-timeseries-sfc61l2q6tv.nc"
f_wav = HERE / "data" / "reanalysis-era5-single-levels-timeseries-wav45r1fryh.nc"

sfc = xr.open_dataset(f_sfc, engine="h5netcdf").sel(latitude=35.0, longitude=129.0)
wav = xr.open_dataset(f_wav, engine="h5netcdf").sel(latitude=35.0, longitude=129.0)

df = pd.DataFrame({
    "wind": np.hypot(sfc.u10, sfc.v10).values * KT,
    "gust": sfc.fg10.values * KT,
}, index=pd.to_datetime(sfc.valid_time.values))
df["hs"] = pd.Series(wav.swh.values, index=pd.to_datetime(wav.valid_time.values))
df = df["2000":"2025"].dropna()
print("hours:", len(df))

# provisional thresholds for levels 1, 2, 3 (edit freely)
WIND = [19.4, 28, 34]        # kt: 10 m/s (Korean tug rules), 28 and 34 = Policy
GUST = [np.inf, 35, 40]      # kt: levels 2 and 3 only (PLA gust tables)
HS = [np.inf, np.inf, np.inf]   # waves off for v1

def level_new(w, g, h):
    lv = np.zeros(len(w), dtype=int)
    for k in (1, 2, 3):
        hit = (w >= WIND[k - 1]) | (g >= GUST[k - 1]) | (h >= HS[k - 1])
        lv[hit] = k
    return lv


def events(flag):
    a = flag.astype(int)
    s = np.flatnonzero(np.diff(np.r_[0, a]) == 1)
    e = np.flatnonzero(np.diff(np.r_[a, 0]) == -1)
    d = e - s + 1
    return round(len(d) / (len(a) / 8766), 1), (round(d.mean(), 1) if len(d) else 0)


old = np.digitize(df.wind.values, [22, 28, 34])
new = level_new(df.wind.values, df.gust.values, df.hs.values)

print("\n% of hours at level 0/1/2/3")
print("old (wind only):", np.round(np.bincount(old, minlength=4) / len(df) * 100, 2))
print("new (wind+gust+waves):", np.round(np.bincount(new, minlength=4) / len(df) * 100, 2))

print("\nwhat triggers new level 3 (hours, can overlap)")
print("wind >= 34 kt:", int((df.wind >= 34).sum()),
      "| gust >= 40 kt:", int((df.gust >= 40).sum()),
      "| Hs >= 2.5 m:", int((df.hs >= 2.5).sum()))

print("\nevents per year, mean duration (h)")
for k in (1, 2, 3):
    print(f"level >= {k}:  old", events(old >= k), "  new", events(new >= k))

df = df["2000":"2025"].dropna()
print("hours:", len(df))
df.to_csv(HERE / "weather_busan.csv")
