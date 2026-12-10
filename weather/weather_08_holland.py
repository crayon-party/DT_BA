import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).parent
CELL_LAT, CELL_LON = 35.0, 129.0          # ERA5 sea cell near Busan

# Validation storms (name, season): the strongest passes within ~200 km of the cell
STORMS = [("MAEMI", 2003), ("SONGDA", 2004), ("SANBA", 2012), ("CHABA", 2016),
          ("MAYSAK", 2020), ("HAISHEN", 2020), ("HINNAMNOR", 2022)]

# --- parameters (status in the method note) ---------------------------------
P_AMBIENT = 1010.0      # hPa, Assumed
RHO = 1.15              # kg/m3, air density, Assumed
USA_TO_10MIN = 0.93     # 1-min to 10-min, at-sea: Harper et al. 2010, Table 1.2
GUST_AT_SEA = 1.23      # G(3 s, 600 s), at-sea: Harper et al. 2010, Table 1.1
GUST_OFF_SEA = 1.38     # G(3 s, 600 s), off-sea (sensitivity)
# Storm motion is added as a vector times R*r / (R^2 + r^2): 0.5 at the radius of maximum
# wind, falling with distance (Jelesnianski 1966 form, as used in Zhao et al. 2021, Eq. 14).
INFLOW_OUTER_DEG = 25.0 # inflow angle in the outer region: Harper and Holland 1999, p. 3
INFLOW_FULL_AT = 2.0    # inflow rises linearly from 0 at Rmax to its outer value at this
                        # multiple of Rmax: Assumed (the paper gives only the two ends)
RMAX_DEFAULT_KM = 50.0  # used only where a storm has no radius at all, Assumed
RMAX_SCALES = (0.56, 1.0, 1.83)  # 10th/90th percentile of the radius-fit error (weather_09_radius.py), Derived
NMI, KT = 1.852, 0.514444        # km per nmi, m/s per kt
OMEGA = 7.2921e-5

# --- track data ---------------------------------------------------------------
cols = ["SID", "SEASON", "NAME", "ISO_TIME", "LAT", "LON", "USA_WIND", "USA_RMW",
        "USA_PRES", "TOKYO_WIND", "TOKYO_PRES", "KMA_WIND"]
d = pd.read_csv(HERE / "data" / "ibtracs.WP.list.v04r01.csv",
                usecols=cols, skiprows=[1], low_memory=False)
d["ISO_TIME"] = pd.to_datetime(d["ISO_TIME"])
for c in cols[4:]:
    d[c] = pd.to_numeric(d[c], errors="coerce")

era = pd.read_csv(HERE / "weather_busan.csv", index_col=0, parse_dates=True)


def holland_speed(r_km, vmax_kt, pc_hpa, rmax_km, lat):
    """Axisymmetric 10 m wind (kt) at radius r: Holland (1980) shape, scaled so the
    peak equals the observed Vmax. B = 2 - (Pc - 900) / 160 (limits 1.0 to 2.5)."""
    B = np.clip(2.0 - (pc_hpa - 900.0) / 160.0, 1.0, 2.5)
    dp = max(P_AMBIENT - pc_hpa, 1.0) * 100.0   # keep positive for weak storms
    f = 2 * OMEGA * np.sin(np.radians(lat))

    def shape(r):
        r = np.maximum(r, 1.0) * 1000.0
        x = (rmax_km * 1000.0 / r) ** B
        return np.sqrt(B / RHO * dp * x * np.exp(-x) + (r * f / 2) ** 2) - r * f / 2

    grid = np.linspace(2, 600, 600)
    peak = shape(grid).max()
    return vmax_kt * shape(r_km) / peak


def hourly_storm(name, year):
    s = d[(d.NAME == name) & (d.SEASON == year)].sort_values("ISO_TIME")
    s = s[s.groupby("ISO_TIME").ISO_TIME.transform("size") >= 1].drop_duplicates("ISO_TIME")
    # wind at 10 min: JMA first, then KMA, then USA 1-min x 0.93
    v = s.TOKYO_WIND.fillna(s.KMA_WIND).fillna(s.USA_WIND * USA_TO_10MIN)
    p = s.TOKYO_PRES.fillna(s.USA_PRES)
    rm = s.USA_RMW * NMI
    t = s.ISO_TIME.values.astype("datetime64[h]")
    hours = np.arange(t[0], t[-1] + np.timedelta64(1, "h"), dtype="datetime64[h]")
    th = (t - t[0]).astype(float)
    hh = (hours - t[0]).astype(float)

    def interp(x, y):
        ok = ~np.isnan(y)
        if ok.sum() < 2:
            return np.full(hh.shape, np.nan)
        out = np.interp(hh, x[ok], y[ok])
        out[(hh < x[ok][0]) | (hh > x[ok][-1])] = np.nan      # no extrapolation
        return out

    out = pd.DataFrame({
        "lat": interp(th, s.LAT.values), "lon": interp(th, s.LON.values),
        "vmax": interp(th, v.values), "pc": interp(th, p.values),
        "rmax": interp(th, rm.values)}, index=pd.DatetimeIndex(hours))
    # radius: interpolated along the track; held at its first/last value outside the
    # reported range; the default only if the storm has no radius at all
    out["rmax"] = RMAX_DEFAULT_KM if out.rmax.isna().all() else out.rmax.ffill().bfill()
    return out


def cell_wind(trk, rmax_scale=1.0, split_motion=True):
    """Modelled 10-min mean wind (kt) at the cell, hour by hour.
    split_motion=True (default): the profile peak is the IBTrACS maximum wind minus the
    motion contribution at the radius of maximum wind (0.5 x forward speed), so profile
    plus motion peaks at about the IBTrACS value.
    split_motion=False: the profile peak equals the IBTrACS maximum wind and motion is
    added on top; the motion is then counted twice on the right side (upper variant)."""
    km = 111.19
    dx = (CELL_LON - trk.lon) * np.cos(np.radians(CELL_LAT)) * km    # storm -> cell, east
    dy = (CELL_LAT - trk.lat) * km                                   # storm -> cell, north
    r = np.hypot(dx, dy)
    # storm motion (km/h) from the track, per hour
    ux = trk.lon.diff().bfill() * np.cos(np.radians(trk.lat)) * km
    uy = trk.lat.diff().bfill() * km
    uy, ux = uy.where(uy.notna(), 0), ux.where(ux.notna(), 0)
    rh_x, rh_y = dx / r.clip(lower=1), dy / r.clip(lower=1)           # unit radial
    rmax_h = (trk.rmax * rmax_scale).values
    ramp = np.clip((r.values / rmax_h - 1.0) / (INFLOW_FULL_AT - 1.0), 0.0, 1.0)
    ph = np.radians(INFLOW_OUTER_DEG * ramp)                          # radius-dependent inflow
    wx = np.cos(ph) * (-rh_y) - np.sin(ph) * rh_x                     # cyclonic, inflow
    wy = np.cos(ph) * rh_x - np.sin(ph) * rh_y
    speed_kt = np.hypot(ux, uy) / 1.852                               # forward speed, kt
    vmax_eff = trk.vmax - 0.5 * speed_kt if split_motion else trk.vmax
    vmax_eff = np.maximum(vmax_eff, 0.5 * trk.vmax)                   # guard for fast storms
    v = np.array([holland_speed(r.iloc[i], vmax_eff.iloc[i], trk.pc.iloc[i],
                                trk.rmax.iloc[i] * rmax_scale, trk.lat.iloc[i])
                  if not np.isnan(trk.vmax.iloc[i] + trk.pc.iloc[i]) else np.nan
                  for i in range(len(trk))])
    share = rmax_h * r.values / (rmax_h ** 2 + r.values ** 2)         # Jelesnianski factor
    c_kt = share * speed_kt
    tx, ty = ux / np.hypot(ux, uy).clip(lower=1e-6), uy / np.hypot(ux, uy).clip(lower=1e-6)
    total_x = v * wx + c_kt * tx
    total_y = v * wy + c_kt * ty
    return pd.Series(np.hypot(total_x, total_y), index=trk.index), r


print(f"{'storm':<14}{'min km':>7}{'Vmax@min':>9}{'ERA5 w':>8}{'ERA5 g':>8}"
      f"{'model w':>9}{'model g':>9}{'w ratio':>8}{'dt h':>6}{'no-split w':>11}{'ns ratio':>9}"
      f"   model w at Rmax x{RMAX_SCALES[0]}/{RMAX_SCALES[1]}/{RMAX_SCALES[2]}")
for name, year in STORMS:
    trk = hourly_storm(name, year)
    w, r = cell_wind(trk)
    near = r.idxmin()
    win = slice(near - pd.Timedelta(hours=48), near + pd.Timedelta(hours=48))
    e = era.loc[win]
    mw = w.loc[win]
    if mw.dropna().empty:
        print(f"{name:<14} no valid track hours near the cell")
        continue
    sens = []
    for sc in RMAX_SCALES:
        ww, _ = cell_wind(trk, sc)
        sens.append(ww.loc[win].max())
    sw, _ = cell_wind(trk, split_motion=False)
    sw = sw.loc[win].max()
    t_era, t_mod = e.wind.idxmax(), mw.idxmax()
    print(f"{name:<14}{r.min():>7.0f}{trk.vmax.loc[near]:>9.0f}{e.wind.max():>8.1f}{e.gust.max():>8.1f}"
          f"{mw.max():>9.1f}{mw.max() * GUST_AT_SEA:>9.1f}{mw.max() / e.wind.max():>8.2f}"
          f"{(t_mod - t_era) / pd.Timedelta(hours=1):>6.0f}{sw:>11.1f}{sw / e.wind.max():>9.2f}   "
          + " / ".join(f"{x:.1f}" for x in sens))

print(f"\nmodel gust = wind x {GUST_AT_SEA} (at-sea, G(3 s, 600 s)); off-sea would be x{GUST_OFF_SEA}.")
print("ERA5 w / g = peak hourly wind and gust (kt) at the cell within 48 h of closest approach.")
print("model w uses the split (profile peak = Vmax minus the motion term); no-split w adds motion on top of Vmax (upper variant).")
print("Vmax@min = IBTrACS 10-min Vmax (kt) at closest approach.")
print("w ratio = model peak wind / ERA5 peak wind. dt = model peak time minus ERA5 peak time (h).")
