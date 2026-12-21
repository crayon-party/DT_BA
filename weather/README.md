# Weather model for maritime digital twins

ERA5 point series -> weather levels from operating limits -> 7-day block-bootstrap generator
-> optional typhoon overlay (storm insertion from IBTrACS) -> validation against buoys.
Everything is run from this folder, one site at a time (`--site A` ... `--site E`).

## 1. Environment

- Python 3.10 (the bytecode in `__pycache__` is cpython-310).
- Packages: numpy, pandas, scipy, xarray with the `h5netcdf` engine (reads the ERA5 files), matplotlib (plots only).
- Versions used for the paper: Python 3.10.22, numpy 1.26.4, pandas 2.3.3, scipy 1.13.1, xarray 2025.6.1, h5netcdf 1.8.3, matplotlib 3.9.4.
  NumPy does not promise identical random streams across versions, so keep the numpy version with the results.
- KMA buoy download only: an API Hub key in the environment variable `KMA_AUTHKEY` (never written to a file).

## 2. Inputs and where they come from

| Input | Source | File |
|---|---|---|
| ERA5 hourly time series, single levels | Copernicus CDS, dataset `reanalysis-era5-single-levels-timeseries`. Surface file 0.25 deg (u10, v10, fg10, plus extras), wave file 0.5 deg (swh, mwp, mwd). Hourly, 2000-2025 used. | `data/<site>/era5_sfc.nc`, `era5_wav.nc` (this project: `data/<site>_long/`) |
| Typhoon best tracks | IBTrACS v04r01, West Pacific, NOAA NCEI (doi:10.25921/82ty-9e16). 10-min winds (JMA, then KMA) are used first; USA 1-min winds are converted with x0.93 (Harper et al. 2010). | `data/ibtracs.WP.list.v04r01.csv` |
| Buoy observations | KMA API Hub, `kma_buoy2.php`, hourly QC in `weather_tools.load_buoy`. Wind is the :00 reading; gust is the highest of the :30 and :00 readings. | `data/kma_api/<station>_<year>.csv` |
| Buoy sensor height | KMA API Hub, ocean-buoy station list (`SeaMtlyInfoService/getBuoyLstTbl`, field `ht_wd`): 3.6-4.4 m at every station used. Buoy wind is multiplied by 1.10 (range 1.08-1.12) to reach 10 m; `--height-factor 1.0` gives raw values. | `weather_typhoon.py`, `weather_validate.py` |

ERA5 wind is the instantaneous value each hour (`hypot(u10, v10)` x 1.94384 kt); gust is `fg10` x 1.94384 (maximum 3 s gust since the previous post-processing). No bias correction is applied to ERA5.

## 3. Sites and private files

Real names, coordinates and buoy numbers live only in these files. **Do not publish them:**
`sites.json`, `buoy_stations.csv`, `results/buoy_coverage.csv`, `data/README.txt` (names the port and gives the download box).
`sites.example.json` is the publishable template (labels, splits and folder layout). `python weather_sites.py` lists the sites and which files exist (read-only).

## 4. Run order (per site; replace A)

| Step | Command | Writes |
|---|---|---|
| 0 | `python weather_sites.py --site A` | nothing (checks files) |
| 1 | `python weather_05_series.py --site A` | the site's hourly series (wind, gust, hs, extras) |
| 2 | `python weather_10_kma_buoy.py --stn <id> --years 2000-2025` then `python weather_16_buoy_summary.py` | `data/kma_api/`, `results/buoy_coverage.csv` |
| 3 | `python weather_validate.py generator --site A --plot --tag waves` | `results/<site>/spell_check_waves.csv` and `.png` |
| 3b | `python weather_validate.py interannual --site A --tag waves` | `results/<site>/interannual_waves.csv` (spread between years and week-to-week link, block lengths 7 / 14 / 28 d) |
| 4 | `python weather_validate.py buoy --site A` (`--only stats`, `spells` or `extras`) | `results/<site>/buoy_spells_<stn>.csv`, printout |
| 5 | `python weather_typhoon.py list --site A`, `... field --site A`, `... radius --site A` | `typhoons.csv`, `typhoon_field.csv`, `radius_fit.csv` |
| 6 | `python weather_storms.py --site A --pool-only`, then `python weather_storms.py --site A` | `storm_pool<tag>.csv`, `storm_check<tag>.txt`, `data/<site>_long/storm_scenario<tag>_x<k>.npy`, `storm_log<tag>.csv` |
| 7 | `python weather_06_stress.py --site A` | stress windows (worst 7-day windows of 2000-2021) |
| 8 | `python weather_export.py --site A --tag v4` | `export/A/`: the weather feed for a twin (section 8) |

`--tag t` adds `_t` to output names (the script puts the underscore in; do not type it).
Site A keeps its older paths: its results are in `results/` (not `results/A/`) and its data in `data/A_long/`.
Plots and the storm scenarios are large; `data/` and the `.npy` files are not meant for git.

## 5. Fixed settings

| Setting | Value | Where |
|---|---|---|
| Splits | train 2000-2017, valid 2018-2021, test 2022-2025 | `sites.json` |
| Years | 8760 h, 29 Feb dropped | generator |
| Block length | 7 days, the twin's episode length (`--block-days` in `weather_validate.py generator`; fixed in `weather_storms.py`). 3, 14 and 28 days were also tested: `results/<site>/spell_check_waves_b<d>.csv` | |
| Synthetic years, seed | 500, 42 (storm schedule uses seed + 1) | |
| Levels 1 / 2 / 3 | wind 19.4 / 28 / 34 kt, gust inf / 35 / 40 kt, Hs 1.5 / 2.0 / 3.0 m | `weather_config.py` |
| Storm pool | centre within 370 km (200 NM) of the site point, training years only; window +-48 h around closest approach | `weather_storms.py` |
| Storm model | Holland wind field, Rmax fitted from IBTrACS, 1-min to 10-min x0.93, gust x1.23 at sea | `weather_typhoon.py` |
| Hs growth in storms | `Hs' = Hs x (wind'/wind)^1.5`, capped at 1.25 x the largest Hs in the pool windows | `--hs-exponent` |

The operating limits in `weather_config.py` are not options: they describe the twin's real limits. Storm parameters are options; they are listed with their defaults in section 7.

## 6. How the storm overlay behaves

- At intensity 1.0 with no shift and radius scale 1 the overlay changes nothing: each inserted window is the real ERA5 window. That checks the plumbing, not the overlay. The overlay is judged by the field check (`weather_typhoon.py field`) and used as scenarios.
- The overlay adds only the change in the modelled storm wind to the real ERA5 window.
- Storms whose track carries no wind near the site are left out of the pool; their windows are still masked from the background and counted in the storm rate.
- The background is built from storm-free 7-day blocks of the training years (`--background masked`, default).

## 7. Scenarios: what you can change

A scenario is one run of `weather_storms.py`: a set of synthetic years with typhoons inserted. Everything is chosen on the command line; no script needs editing. Give each scenario its own `--tag` and any number of them can sit side by side.

### 7.1 How a scenario is built

1. **Background.** `--years` synthetic years (default 500, seed 42). Each year is made of 7-day blocks; each block comes from the same calendar position of a random training year, so seasons are kept. Only storm-free blocks are drawn (`--background masked`). A position with fewer than `--min-eligible` (5) storm-free years uses the least affected years instead.
2. **Storm pool.** The storms of 2000-2025 whose centre came within `--select` km of the site point (370 km = 200 NM). The default pool is the training-year storms that bring some modelled wind to the site. Storms with no modelled wind there are not replayed, but their windows are still masked from the background and they are counted in the storm rate. `--storms` replaces the pool with named storms.
3. **Schedule.** Drawn once (seed + 1), so every intensity set gets the same storms.
   - How many per year: Poisson with mean = observed training storms per year x `--rate-scale`; or exactly `--n-storms`; or 1 if `--storms` is given.
   - Which storm: drawn uniformly from the pool, with replacement (the same storm can appear in several years, or twice in one).
   - When: at its own real calendar date, moved by a random whole number of days within `--date-jitter-days`.
   - Where: its real track moved by `--shift-km` (east, north) plus a random move of sd `--shift-sd-km` in each direction.
4. **Storm weather.** The real ERA5 window of that storm (`--window` hours either side of the closest approach) is kept and changed by the difference between two modelled (Holland) winds: the scenario's (moved track, scaled radius, times the intensity multiplier) and the real track's. With the real track, radius scale 1 and multiplier 1, the window is the real ERA5 window. Gust keeps that hour's real gust factor, capped at the 95th percentile of gust / wind at 30 kt or more in the pool. Hs becomes Hs x (new wind / old wind)^`--hs-exponent`, capped at 1.25 x the largest Hs in the pool windows.
5. **Insertion.** The window replaces the background hours. Where two windows overlap the later storm wins; a window running past the start or end of a year is cut.
6. **Files.** `storm_scenario<tag>_x<k>.npy` (one per intensity), `storm_log<tag>.csv`, `storm_pool<tag>.csv`, `storm_check<tag>.txt`. `weather_export.py` turns these into the feed (section 8).

Reference for the default rate: 2.72 storms a year within 370 km of site A in the training years 2000-2017 (2.92 over all 26 years). The coast-wide climate normal, as reported for KIOST data (Herald Corp), is 3.27 typhoons a year within 200 NM of the Korean coastline in 1991-2020. About 1 storm a year gives 20 kt or more of modelled wind at site A and 0.5 a year gives 34 kt or more, so most counted storms are weak at the site.

### 7.2 Options of `weather_storms.py`

| Option | Default | What it does |
|---|---|---|
| `--site A` | required | site label in `sites.json` |
| `--years N` | 500 | number of synthetic years |
| `--seed N` | 42 | random seed (the schedule uses seed + 1); change it to repeat a scenario with other random years and storms |
| `--rate-scale 2` | 1 | x the observed number of storms per year |
| `--n-storms 3` | off | exactly 3 storms in every year instead of a random number; overrides the rate |
| `--storms MAYSAK:2020,HAISHEN:2020` | off | draw only from these storms; 1 per year unless `--n-storms` is set. Any storm of 2000-2025 within `--select` km, validation and test years included; names as in `storm_pool<tag>.csv`. A storm not found stops the run; one with no modelled wind at the site is dropped |
| `--select 370` | 370 | how far from the site point a storm's centre may pass (km); changes the pool and the observed rate |
| `--window 48` | 48 | hours either side of the closest approach that are replaced |
| `--date-jitter-days 3` | 0 | move each storm up to +-3 days from its real date (uniform whole days) |
| `--shift-km 0,-60` | 0,0 | move every track (east, north) km; here 60 km south |
| `--shift-sd-km 50` | 0 | also move each track at random, sd 50 km in each direction (added to `--shift-km`) |
| `--rmax-scale 1.83` | 1 | scale the storm radius; 0.56 and 1.83 are the 10th and 90th percentile of the fitted radius |
| `--intensity 1,1.2` | 1.0,1.1,1.2 | multiply the modelled storm wind; one scenario file per value |
| `--hs-exponent 1.5` | 1.5 | Hs growth with wind (an assumption; report a range) |
| `--background masked` | masked | `asis` = plain bootstrap including real storm hours (real storms stay in the background next to the inserted ones) |
| `--min-eligible 5` | 5 | storm-free years a block position needs |
| `--tag t` | none | suffix on every output name; the script adds the underscore, do not type it |
| `--pool-only` | off | build the pool and compare it with ERA5, write `storm_pool<tag>.csv`, stop; no scenario is written |
| `--save-background` | off | also save the background without storms (`storm_background<tag>.npy`) |

### 7.3 Example scenarios (replace A)

```
# default: observed rate, intensity sets 1.0 / 1.1 / 1.2
python weather_storms.py --site A --tag v4

# more storms: twice the observed rate, or exactly 3 in every year
python weather_storms.py --site A --rate-scale 2 --tag rate2
python weather_storms.py --site A --n-storms 3 --tag n3

# tracks 60 km further south
python weather_storms.py --site A --shift-km 0,-60 --tag south60

# every track moved at random, sd 50 km
python weather_storms.py --site A --shift-sd-km 50 --tag shift50b

# replay two named storms, one a year, at observed strength (x1) only
python weather_storms.py --site A --storms MAYSAK:2020,HAISHEN:2020 --intensity 1 --tag named

# a stronger set
python weather_storms.py --site A --intensity 1,1.2 --tag strong
```

Then export each one (the export `--intensity` must list files that exist; its default is 1):

```
python weather_export.py --site A --tag rate2 --intensity 1
python weather_export.py --site A --tag v4 --intensity 1,1.1,1.2
```

Only the default and the random-shift scenario have been run on real data so far; the others are written from the script's options.

### 7.4 Where a choice shows up in the export

| Choice | Where |
|---|---|
| Which storms, how many | `storm_id` in the hourly table; one row per storm in the warnings table |
| Intensity | `_x<k>` in the file names |
| Date jitter | `time_shift_days` in the warnings table (`closest_approach_hour` includes it) |
| Track shift | `track_shift_east_km`, `track_shift_north_km` in the warnings table (0 when no shift) |
| Years, seed, background, storm rule, radius scale, shifts, window, Hs exponent | `generator_settings` in the JSON (copied from `storm_check<tag>.txt`, which also has `--select` and the pool) |

### 7.5 Other things you can do

- **Several feeds at once:** one tag per scenario; `--intensity 1,1.1,1.2` exports all sets of a tag in one go.
- **Real years in the same layout:** `weather_export.py --site A --real test` (or `train`, `valid`), to run a twin on real and synthetic weather the same way.
- **Smaller exports:** `--years 50` writes the first 50 synthetic years only; `--plain` writes `.csv` instead of `.csv.gz`.
- **Other warning lead times:** `--lead 24,12,48` (hours; the first is the main case). `--window` in the export must equal the storm run's `--window`.
- **Other operating limits:** the `level` column comes from `weather_config.py`. A twin with other limits can recompute levels from `wind_kt`, `gust_kt`, `hs_m`, or change its limits there and export again. They are not scenario options.
- **Other block length (check only):** `weather_validate.py generator --block-days 14 --tag waves_b14`; `weather_validate.py interannual` compares 7 / 14 / 28 days. The storm script uses 7 days.
- **Other Hs limits, other splits (this run only):** `weather_validate.py ... --hs 1.5,2.0,3.0`, `--train 2000-2017 --valid 2018-2021 --test 2022-2025`.
- **Look at storms before choosing:** `weather_typhoon.py list --site A --radius 370`; `weather_typhoon.py field --storms NAME:YEAR` compares one named storm with the buoys; `--pool-only` shows the pool and its modelled winds.
- **A new site:** add it to `sites.json` (private), then run steps 0-8 with `--site <label>`.
- **Worst-case windows:** `weather_06_stress.py --site A` lists the worst 7-day windows of 2000-2021.

### 7.6 Keep in mind

- The intensity multiplier acts on the modelled wind, not on ERA5: the change added to ERA5 is (k - 1) x modelled wind. Where the model is above ERA5, `x1.1` is a larger change than 10% of ERA5 wind.
- Shifted or stronger storms can give gusts well above anything in the record; treat them as an upper bound, not a forecast.
- The Hs exponent is an assumption; the share of years above the Hs record depends on it (22-32% of years at one site at intensity x1.2, across exponents 1.0-2.0).
- At the observed rate about 19% of storms overlap another storm's window in the same year; with `--rate-scale` above 1 this share rises.
- The model wind is low more than about 100 km from the track (see the field check), so far storms are weak in the scenarios.
- `--storms` can name storms from validation and test years. If an agent was tuned or tested on those years, say so when reporting results on such scenarios.

## 8. Output: what a twin receives

Raw files written by `weather_storms.py` (in `data/<site>_long/`):
- `storm_scenario<tag>_x<k>.npy`: float32, shape (years x 8760, 3) = wind (kt), gust (kt), Hs (m). One file per intensity multiplier k.
- `storm_log<tag>.csv`: one row per inserted storm: `year`, `storm`, `hour_of_year` (closest approach, time shift included), `time_shift_days`, `track_shift_east_km`, `track_shift_north_km`.
- `storm_background<tag>.npy` (with `--save-background`): the same without storms.

The weather feed (`python weather_export.py`, writes new files into `export/<site>/` and overwrites nothing unless `--force`):

| File | Content |
|---|---|
| `weather_<site><tag>_x<k>.csv.gz` | hourly table: `year`, `hour`, `wind_kt`, `gust_kt`, `hs_m`, `level`, `storm_id` |
| `warnings_<site><tag>_x<k>.csv` | one row per inserted typhoon: `year`, `storm`, `closest_approach_hour`, `warning_hour_24h` (and 12 h, 48 h), `peak_wind_kt`, `peak_gust_kt`, `peak_hs_m`, `max_level`, `first_hour_level2`, `first_hour_level3`, `time_shift_days`, `track_shift_east_km`, `track_shift_north_km` |
| `weather_<site><tag>_x<k>.json` | units, the operating limits used, scenario settings, data sources, assumptions |
| `weather_<site>_real_<split>.csv.gz` (`--real test`) | real ERA5 years in the same layout (`year` = calendar year, no storm ids, no warnings) |

- `hour` is the hour of the 8760-hour year (0 = 1 January 00:00 UTC, 29 February dropped), so seasons are kept. Synthetic years have no calendar dates.
- `level` (0-3) comes from the operating limits in `weather_config.py`, computed from the numbers in the file. A twin with other limits can apply them to `wind_kt`, `gust_kt` and `hs_m` itself, or set its limits in `weather_config.py` and export again.
- `storm_id` is the inserted typhoon whose window (+-48 h around its closest approach) covers the hour; empty means background. Where two windows overlap, the later storm wins, as in `weather_storms.py`.
- Warnings assume a perfect forecast of the storm that follows (peaks are those of that scenario's window); a negative `warning_hour` falls before the start of that synthetic year. Forecast error is a separate sensitivity.
- An episode is any slice of the table, 168 hours for the berth twin: `w[w.year == 7].iloc[t:t + 168]`.
- Status: checked on real exports for site A (values, levels and warnings recomputed from the raw `.npy` files and the storm log). Do the same check on the first export of each new site.

## 9. Legacy scripts (not part of the pipeline above)

`weather_02_explore.py`, `weather_03_ar.py`, `weather_04_sets.py`: first single-site exploration (includes the early 3 / 7 / 14-day block sweep). `weather_07_typhoons.py`, `weather_08_holland.py`, `weather_09_radius.py`: replaced by `weather_typhoon.py`. `weather_14_correct.py`: quantile-mapping correction toward the buoys, tested and not applied. `old/`: earlier loaders.

## 10. Quick check on a new copy

1. `python weather_sites.py` (lists sites and missing files).
2. `python weather_validate.py generator --site A --years 50 --tag smoke` (light; no storms).
3. Compare `results/<site>/spell_check_waves.csv` with your own run at 500 years if the numpy version matches.
