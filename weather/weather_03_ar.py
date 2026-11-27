import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

HERE = Path(__file__).parent
wind = pd.read_csv(HERE / "wind_busan_kt.csv",
                   index_col=0, parse_dates=True)["wind_kt"]
train = wind["2000":"2017"]

# same per-month Gaussian transform as step 3a
z = pd.Series(index=train.index, dtype=float)
for m in range(1, 13):
    s = train[train.index.month == m]
    z[s.index] = stats.norm.ppf((s.rank() - 0.5) / len(s))
zv = z.values


def fit_ar(zv, p):
    """Least-squares AR(p): z[t] from z[t-1] ... z[t-p]."""
    n = len(zv)
    X = np.column_stack([zv[p - k - 1:n - k - 1] for k in range(p)])
    y = zv[p:]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, (y - X @ coef).var()


def simulate(coef, sigma, n, seed=0):
    rng = np.random.default_rng(seed)
    p, burn = len(coef), 1000
    e = rng.normal(0, sigma, n + burn)
    x = np.zeros(n + burn)
    for t in range(p, n + burn):
        x[t] = coef @ x[t - p:t][::-1] + e[t]
    return x[burn:]


def acf(x, lags):
    return [np.corrcoef(x[:-l], x[l:])[0, 1] for l in lags]


lags = (1, 6, 12, 24, 48)
print("real          ", np.round(acf(zv, lags), 2))

for p in (1, 2, 3, 6, 12, 24):
    coef, var = fit_ar(zv, p)
    sim = simulate(coef, np.sqrt(var), len(zv))
    aic = len(zv) * np.log(var) + 2 * p
    print(f"AR({p:2d})  AIC {aic:10.0f}  sim ACF", np.round(acf(sim, lags), 2))


# ---- Step 4: generate and compare event statistics ----
P = 24
coef, var = fit_ar(zv, P)
years = 100
n = years * 8766
zs = simulate(coef, np.sqrt(var), n, seed=1)
idx = pd.date_range("2000-01-01", periods=n, freq="h")

# back-transform month by month, using the training distribution
ws = np.empty(n)
for m in range(1, 13):
    mask = idx.month == m
    u = stats.norm.cdf(zs[mask])
    ws[mask] = np.quantile(train[train.index.month == m].values, u)
sim = pd.Series(ws, index=idx)


def event_stats(s, thr):
    """Events per year and mean duration (h) of runs at or above thr."""
    above = (s.values >= thr).astype(int)
    starts = np.flatnonzero(np.diff(np.r_[0, above]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[above, 0]) == -1)
    dur = ends - starts + 1
    return len(dur) / (len(s) / 8766), (dur.mean() if len(dur) else 0)


valid = wind["2018":"2021"]
print("thr   train(ev/yr, h)   valid(ev/yr, h)   sim(ev/yr, h)")
for thr in (22, 28, 34):
    a, b, c = (event_stats(s, thr) for s in (train, valid, sim))
    print(thr, np.round(a, 1), np.round(b, 1), np.round(c, 1))


# ---- Step 4b: is the noise smaller during storms? ----
p = 24
n = len(zv)
X = np.column_stack([zv[p - k - 1:n - k - 1] for k in range(p)])
resid = zv[p:] - X @ coef            # coef = AR(24) from step 4
prev = zv[p - 1:n - 1]               # z one hour earlier
grp = pd.cut(prev, [-9, -1, 0, 1, 2, 9])
print(pd.Series(resid).groupby(grp, observed=False).agg(["count", "std"]))

# ---- Step 4c: merge events separated by short dips ----
def event_stats_gap(s, thr, gap):
    above = (s.values >= thr).astype(int)
    starts = np.flatnonzero(np.diff(np.r_[0, above]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[above, 0]) == -1)
    if len(starts) == 0:
        return 0.0, 0.0
    ms, me = [starts[0]], [ends[0]]
    for st, en in zip(starts[1:], ends[1:]):
        if st - me[-1] - 1 <= gap:      # dip of <= gap hours: same event
            me[-1] = en
        else:
            ms.append(st)
            me.append(en)
    dur = np.array(me) - np.array(ms) + 1
    return len(dur) / (len(s) / 8766), dur.mean()


print("gap thr   train(ev/yr, h)   sim(ev/yr, h)")
for gap in (0, 2, 3, 6):
    for thr in (22, 28, 34):
        a = event_stats_gap(train, thr, gap)
        c = event_stats_gap(sim, thr, gap)
        print(gap, thr, np.round(a, 1), np.round(c, 1))


# ---- Step 5: block bootstrap ----
tr = train[~((train.index.month == 2) & (train.index.day == 29))]
arr = tr.values.reshape(18, 8760)        # one row per training year


def block_bootstrap(arr, years, block_days, seed=0):
    rng = np.random.default_rng(seed)
    L = block_days * 24
    out = []
    for _ in range(years):
        for start in range(0, 8760, L):  # same calendar position each block
            y = rng.integers(arr.shape[0])
            out.append(arr[y, start:start + L])
    return pd.Series(np.concatenate(out))


print("block(d) gap thr   real(ev/yr, h)   boot(ev/yr, h)")
for bd in (3, 7, 14):
    boot = block_bootstrap(arr, 100, bd)
    for gap in (0, 6):
        for thr in (22, 28, 34):
            a = event_stats_gap(train, thr, gap)
            c = event_stats_gap(boot, thr, gap)
            print(bd, gap, thr, np.round(a, 1), np.round(c, 1))
