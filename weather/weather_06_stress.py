import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import weather_config as cfg
from weather_config import to_level

HERE = Path(__file__).parent
ap = argparse.ArgumentParser(description="Stress set: the worst 7-day windows of 2000-2021")
ap.add_argument("--site", default=None,
                help="site label in sites.json (A, B, ...). Without it: weather_busan.csv, files in data/ (old behaviour)")
args = ap.parse_args()

if args.site:
    import weather_sites as ws
    site = ws.load_site(args.site)
    SRC, LAST_YEAR, TRAIN_END, OUT = site.series_csv, site.valid[1], site.train[1], site.data_dir
else:
    SRC, LAST_YEAR, TRAIN_END, OUT = HERE / "weather_busan.csv", 2021, 2017, HERE / "data"

df = pd.read_csv(SRC, index_col=0, parse_dates=True)[["wind", "gust", "hs"]]
df = df[:str(LAST_YEAR)]     # stress windows come from 2000-2021 only; test years stay untouched
print("Levels in use (kt, kt, m):  wind", cfg.WIND, " gust", cfg.GUST, " Hs", cfg.HS)
print(f"Source {SRC.name if not args.site else 'site ' + args.site}, hours up to {LAST_YEAR}: {len(df)}\n")

EPISODE_DAYS = 7     # set to the environment's episode length
N_WINDOWS = 10
L = EPISODE_DAYS * 24

w, g, h = df.wind.values, df.gust.values, df.hs.values
lv = to_level(w, g, h)


def roll_sum(a):
    """Sum over the window starting at each hour i (hours i .. i+L-1)."""
    c = np.r_[0, np.cumsum(a)]
    return c[L:] - c[:-L]


n3 = roll_sum(lv >= 3)                                   # hours at level 3
n2 = roll_sum(lv >= 2)                                   # hours at level 2 or 3
peak = pd.Series(g).rolling(L).max().values[L - 1:]      # peak gust in window

# worst first: most level-3 hours, then level-2 hours, then peak gust
order = np.lexsort((-peak, -n2, -n3))

chosen = []
for i in order:
    if all(abs(i - j) >= L for j in chosen):             # no overlapping windows
        chosen.append(i)
    if len(chosen) == N_WINDOWS:
        break

print("rank  start       h at L3  h at L2+  peak gust (kt)  in train years")
for r, i in enumerate(chosen, 1):
    t = df.index[i]
    print(f"{r:>4}  {t:%Y-%m-%d}  {n3[i]:>7}  {n2[i]:>8}  {peak[i]:>14.1f}  {t.year <= TRAIN_END}")

win = np.stack([df.values[i:i + L] for i in chosen])     # shape (N, L, 3)
OUT.mkdir(parents=True, exist_ok=True)
np.save(OUT / "stress_windows.npy", win.astype(np.float32))


def share3(x):
    lvl = to_level(x[..., 0].ravel(), x[..., 1].ravel(), x[..., 2].ravel())
    return (lvl == 3).mean() * 100


print(f"\nshare of hours at level 3: original {share3(win):.1f}%")
for s in (1.1, 1.2):
    a = win.copy()
    a[..., 0:2] *= s                                      # scale wind and gust
    np.save(OUT / f"stress_windows_x{s}.npy", a.astype(np.float32))
    print(f"                           x{s}: {share3(a):.1f}%")
