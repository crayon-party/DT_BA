"""Fit the radius of maximum wind (Rmax) from IBTrACS, 2000-2025.

Rmax is the weakest input of the Holland wind field (weather_08_holland.py). The papers'
radius formulas overestimated our IBTrACS radii, so a relation is fitted from our own
sample (status: Derived):

    ln(Rmax_km) = a + b * (1010 - Pc) + c * lat        (c dropped if it does not help)

The spread left over after the fit is used as the sensitivity range for Rmax, in place
of the arbitrary x0.75 / x1.5.

Checks built in:
  - cross-validation by STORM (points of one storm are never split between fit and test)
  - bootstrap by storm for the coefficient ranges
  - a constant-radius model as the baseline to beat
"""
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).parent
CELL_LAT, CELL_LON = 35.0, 129.0     # ERA5 sea cell near Busan
RADIUS_KM = 800.0                    # use track points this close to the cell
PC_MAX = 1000.0                      # hPa: weaker points have no meaningful radius
P_AMBIENT = 1010.0                   # hPa, same value as weather_08_holland.py
NMI = 1.852                          # km per nautical mile
N_FOLDS, N_BOOT, SEED = 5, 1000, 0
SIMPLER_WITHIN = 0.01                # prefer the simpler model if its CV sigma is this close

VALIDATION = [("MAEMI", 2003), ("SONGDA", 2004), ("SANBA", 2012), ("CHABA", 2016),
              ("MAYSAK", 2020), ("HAISHEN", 2020), ("HINNAMNOR", 2022)]

# --- data ---------------------------------------------------------------------
cols = ["SID", "SEASON", "NAME", "ISO_TIME", "LAT", "LON", "USA_RMW", "USA_PRES", "TOKYO_PRES"]
d = pd.read_csv(HERE / "data" / "ibtracs.WP.list.v04r01.csv",
                usecols=cols, skiprows=[1], low_memory=False)    # row 2 holds the units
d["ISO_TIME"] = pd.to_datetime(d["ISO_TIME"])
for c in cols[4:]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d = d[(d.ISO_TIME >= "2000-01-01") & (d.ISO_TIME < "2026-01-01")].copy()

lat0, lon0 = np.radians(CELL_LAT), np.radians(CELL_LON)
la, lo = np.radians(d.LAT), np.radians(d.LON)
a_ = np.sin((la - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(la) * np.sin((lo - lon0) / 2) ** 2
d["dist_km"] = 2 * 6371 * np.arcsin(np.sqrt(a_))
d["pc"] = d.TOKYO_PRES.fillna(d.USA_PRES)          # JMA pressure first, else US (as in script 08)
d["rmw_km"] = d.USA_RMW * NMI

s = d[(d.dist_km <= RADIUS_KM) & (d.pc < PC_MAX) & (d.rmw_km > 0)].dropna(
    subset=["rmw_km", "pc", "LAT"]).reset_index(drop=True)
s["dp"] = P_AMBIENT - s.pc
y = np.log(s.rmw_km.values)

print(f"points: {len(s)}   storms: {s.SID.nunique()}   years: {s.SEASON.min()}-{s.SEASON.max()}")
print(f"IBTrACS Rmax in the sample: median {s.rmw_km.median():.0f} km, "
      f"10th-90th percentile {s.rmw_km.quantile(.1):.0f}-{s.rmw_km.quantile(.9):.0f} km")
print("note: USA_RMW is reported in whole nautical miles, often rounded to 5 or 10.\n")

# --- models ---------------------------------------------------------------------
MODELS = {
    "constant":       lambda t: np.ones((len(t), 1)),
    "pressure":       lambda t: np.column_stack([np.ones(len(t)), t.dp.values]),
    "pressure+lat":   lambda t: np.column_stack([np.ones(len(t)), t.dp.values, t.LAT.values]),
}


def fit(X, yy):
    return np.linalg.lstsq(X, yy, rcond=None)[0]


rng = np.random.default_rng(SEED)
sids = s.SID.unique()
rng.shuffle(sids)
fold = {sid: i % N_FOLDS for i, sid in enumerate(sids)}
s["fold"] = s.SID.map(fold)

rows, cv_resid = [], {}
sst = np.sum((y - y.mean()) ** 2)
for name, design in MODELS.items():
    X = design(s)
    beta = fit(X, y)
    r2_in = 1 - np.sum((y - X @ beta) ** 2) / sst
    pred = np.empty_like(y)
    for k in range(N_FOLDS):
        tr, te = (s.fold != k).values, (s.fold == k).values
        pred[te] = X[te] @ fit(X[tr], y[tr])
    res = y - pred
    cv_resid[name] = res
    rows.append((name, r2_in, 1 - np.sum(res ** 2) / sst, res.std(ddof=1)))

print("model          in-sample R2   out-of-storm R2   out-of-storm sigma (ln units)")
for name, r2i, r2c, sg in rows:
    print(f"{name:<14}{r2i:>12.3f}{r2c:>17.3f}{sg:>20.3f}")

best = min(r[3] for r in rows)
order = list(MODELS)                                  # simplest first
chosen = next(n for n in order if dict((r[0], r[3]) for r in rows)[n] <= best + SIMPLER_WITHIN)
print(f"\nchosen model: {chosen} (simplest within {SIMPLER_WITHIN} of the best out-of-storm sigma)")

# --- chosen model: coefficients, ranges, sensitivity factors ---------------------
X = MODELS[chosen](s)
beta = fit(X, y)
groups = {sid: np.where(s.SID.values == sid)[0] for sid in s.SID.unique()}
keys = list(groups)
boot = np.empty((N_BOOT, len(beta)))
for b in range(N_BOOT):
    pick = rng.choice(len(keys), len(keys), replace=True)
    idx = np.concatenate([groups[keys[i]] for i in pick])
    boot[b] = fit(X[idx], y[idx])
lo_, hi_ = np.percentile(boot, [2.5, 97.5], axis=0)
names = {"constant": ["a"], "pressure": ["a", "b (per hPa)"],
         "pressure+lat": ["a", "b (per hPa)", "c (per deg lat)"]}[chosen]
print("\ncoefficients (95% range from resampling storms):")
for n, v, l, h in zip(names, beta, lo_, hi_):
    print(f"  {n:<16}{v:>9.4f}   [{l:.4f}, {h:.4f}]")
print("  ln(Rmax_km) = " + " + ".join(
    [f"{beta[0]:.4f}"] + [f"{b:.4f}*{v}" for b, v in zip(beta[1:], ["(1010-Pc)", "lat"])]))

res = cv_resid[chosen]
sigma = res.std(ddof=1)
p10, p90 = np.percentile(res, [10, 90])
print(f"\nspread left over (out-of-storm): sigma = {sigma:.3f} in ln units")
print(f"  1 sigma range: x{np.exp(-sigma):.2f} to x{np.exp(sigma):.2f} of the fitted radius")
print(f"  10th-90th percentile: x{np.exp(p10):.2f} to x{np.exp(p90):.2f}")
print("  (the old sensitivity cases were x0.75 and x1.5)")

# --- the seven validation storms at closest approach ------------------------------
print("\nvalidation storms at closest approach to the cell:")
print(f"{'storm':<11}{'km':>5}{'Pc':>6}{'lat':>6}{'IBTrACS Rmax':>14}{'fitted Rmax':>13}{'fitted/IBTrACS':>16}")
for name, yr in VALIDATION:
    t = d[(d.NAME == name) & (d.SEASON == yr)]
    t = t.loc[t.dist_km.idxmin()]
    if np.isnan(t.pc):
        print(f"{name:<11}{t.dist_km:>5.0f}   (no pressure)")
        continue
    tt = pd.DataFrame({"dp": [P_AMBIENT - t.pc], "LAT": [t.LAT]})
    fitted = float(np.exp(MODELS[chosen](tt) @ beta)[0])
    obs = f"{t.rmw_km:.0f} km" if t.rmw_km > 0 else "missing"
    ratio = f"{fitted / t.rmw_km:.2f}" if t.rmw_km > 0 else ""
    print(f"{name:<11}{t.dist_km:>5.0f}{t.pc:>6.0f}{t.LAT:>6.1f}{obs:>14}{fitted:>10.0f} km{ratio:>16}")

out = pd.DataFrame([{"model": chosen, "n_points": len(s), "n_storms": s.SID.nunique(),
                     "a": beta[0], "b_per_hPa": beta[1] if len(beta) > 1 else np.nan,
                     "c_per_deg_lat": beta[2] if len(beta) > 2 else np.nan,
                     "sigma_ln": sigma, "p10_ln": p10, "p90_ln": p90}])
out.to_csv(HERE / "radius_fit.csv", index=False)
print("\nsaved radius_fit.csv")
