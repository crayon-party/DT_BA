import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).parent
df = pd.read_csv(HERE / "weather_busan.csv",
                 index_col=0, parse_dates=True)[["wind", "gust", "hs"]]

# v1 level thresholds (kt, m). Waves are off in v1: offshore Hs overstates
# berth conditions.
WIND = [19.4, 28, 34]
GUST = [np.inf, 35, 40]
HS = [np.inf, np.inf, np.inf]


def to_level(x):
    """x[..., 0:3] = wind kt, gust kt, Hs m  ->  level 0..3."""
    w, g, h = x[..., 0], x[..., 1], x[..., 2]
    lv = np.zeros(w.shape, dtype=int)
    for k in (1, 2, 3):
        lv[(w >= WIND[k - 1]) | (g >= GUST[k - 1]) | (h >= HS[k - 1])] = k
    return lv


def to_years(d, y0, y1):
    """Shape (years, 8760, 3); Feb 29 dropped."""
    d = d[str(y0):str(y1)]
    d = d[~((d.index.month == 2) & (d.index.day == 29))]
    return d.values.reshape(y1 - y0 + 1, 8760, 3)


def block_bootstrap(arr, years, block_days, seed):
    rng = np.random.default_rng(seed)
    L = block_days * 24
    out = []
    for _ in range(years):
        for start in range(0, 8760, L):
            y = rng.integers(arr.shape[0])
            out.append(arr[y, start:start + L])
    return np.concatenate(out)          # shape (hours, 3)


train_arr = to_years(df, 2000, 2017)
valid_arr = to_years(df, 2018, 2021)
test_arr = to_years(df, 2022, 2025)
lib = block_bootstrap(train_arr, years=500, block_days=7, seed=42)

(HERE / "data").mkdir(exist_ok=True)
np.save(HERE / "data" / "scenario_train.npy", lib.astype(np.float32))
np.save(HERE / "data" / "real_valid.npy", valid_arr.astype(np.float32))
np.save(HERE / "data" / "real_test.npy", test_arr.astype(np.float32))

for name, a in [("train real", train_arr), ("bootstrap", lib),
                ("valid", valid_arr), ("test", test_arr)]:
    lv = to_level(a.reshape(-1, 3))
    print(f"{name:11s}", np.round(np.bincount(lv, minlength=4) / lv.size * 100, 2))

