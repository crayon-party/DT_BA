import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

FILE = Path(__file__).parent / "data" / "reanalysis-era5-single-levels-timeseries-sfc61l2q6tv.nc"

ds = xr.open_dataset(FILE, engine="h5netcdf")

# the sea cell near Busan
cell = ds.sel(latitude=35.0, longitude=129.0)

# wind speed from the two components, in knots
speed_ms = np.hypot(cell.u10, cell.v10)
speed_kt = speed_ms * 1.94384

wind = pd.Series(speed_kt.values,
                 index=pd.to_datetime(cell.valid_time.values),
                 name="wind_kt")

# drop the partial year 2026
wind = wind[wind.index < "2026-01-01"]

# the data split we agreed on
train = wind["2000":"2017"]
valid = wind["2018":"2021"]
test  = wind["2022":"2025"]

print(len(train), len(valid), len(test))
print(wind.describe())

wind.to_csv("wind_busan_kt.csv")