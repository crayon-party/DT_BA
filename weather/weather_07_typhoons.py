import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).parent
CELL_LAT, CELL_LON = 35.0, 129.0     # ERA5 sea cell near Busan
RADIUS_KM = 370                      # 200 nautical miles
YEARS = 26                           # 2000-2025

cols = ["SID", "SEASON", "NAME", "ISO_TIME", "LAT", "LON",
        "USA_WIND", "USA_RMW", "TOKYO_WIND", "TOKYO_PRES", "KMA_WIND", "STORM_SPEED"]
d = pd.read_csv(HERE / "data" / "ibtracs.WP.list.v04r01.csv",
                usecols=cols, skiprows=[1], low_memory=False)   # row 2 holds the units
d["ISO_TIME"] = pd.to_datetime(d["ISO_TIME"])
for c in cols[4:]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d = d[(d.ISO_TIME >= "2000-01-01") & (d.ISO_TIME < "2026-01-01")]

# great-circle distance from every track point to the cell
lat0, lon0 = np.radians(CELL_LAT), np.radians(CELL_LON)
la, lo = np.radians(d.LAT), np.radians(d.LON)
a = np.sin((la - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(la) * np.sin((lo - lon0) / 2) ** 2
d["dist_km"] = 2 * 6371 * np.arcsin(np.sqrt(a))

# closest track point of each storm
closest = d.loc[d.groupby("SID").dist_km.idxmin()].copy()

print(f"storms 2000-2025: {d.SID.nunique()}")
for R in (200, 370, 500):
    n = int((closest.dist_km <= R).sum())
    print(f"closest point within {R} km: {n} storms ({n / YEARS:.2f} per year)")

near = closest[closest.dist_km <= RADIUS_KM].sort_values("ISO_TIME")
out = near.rename(columns={
    "SEASON": "year", "NAME": "name", "ISO_TIME": "time_utc",
    "TOKYO_WIND": "jma_wind10_kt", "KMA_WIND": "kma_wind10_kt",
    "USA_WIND": "usa_wind1_kt", "TOKYO_PRES": "jma_pres_hpa",
    "USA_RMW": "rmw_nmi", "STORM_SPEED": "speed_kt",
})[["year", "name", "time_utc", "dist_km", "jma_wind10_kt", "kma_wind10_kt",
    "usa_wind1_kt", "jma_pres_hpa", "rmw_nmi", "speed_kt"]]
out["dist_km"] = out["dist_km"].round(0)

out.to_csv(HERE / "typhoons_near_busan.csv", index=False)
print(f"\nwithin {RADIUS_KM} km, in time order (saved to typhoons_near_busan.csv):")
print(out.to_string(index=False))
