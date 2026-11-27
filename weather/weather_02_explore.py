import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).parent
wind = pd.read_csv(HERE / "wind_busan_kt.csv",
                   index_col=0, parse_dates=True)["wind_kt"]
train = wind["2000":"2017"]

fig, ax = plt.subplots(2, 2, figsize=(11, 8))

# 1. seasonal: mean wind and share of hours >= 22 kt, by month
m = train.groupby(train.index.month)
ax[0, 0].bar(range(1, 13), m.mean())
ax[0, 0].set_title("Mean wind by month (kt)")
ax2 = ax[0, 0].twinx()
ax2.plot(range(1, 13), m.apply(lambda s: (s >= 22).mean() * 100), "r-o")
ax2.set_ylabel("% hours >= 22 kt", color="r")

# 2. daily cycle: mean wind by hour of day
h = train.groupby(train.index.hour).mean()
ax[0, 1].plot(h.index, h.values, "-o")
ax[0, 1].set_title("Mean wind by hour of day")

# 3. autocorrelation up to 72 h
lags = range(0, 73)
acf = [train.autocorr(lag=l) for l in lags]
ax[1, 0].plot(lags, acf)
ax[1, 0].set_title("Autocorrelation (hourly lags)")
ax[1, 0].set_xlabel("lag (h)")

# 4. distribution, log y so the tail is visible
ax[1, 1].hist(train, bins=80, log=True)
ax[1, 1].set_title("Distribution (log scale)")
ax[1, 1].set_xlabel("wind (kt)")

plt.tight_layout()
plt.savefig(HERE / "explore.png", dpi=150)
plt.show()

print("ACF at 1h, 6h, 12h, 24h, 48h:",
      [round(acf[l], 2) for l in (1, 6, 12, 24, 48)])