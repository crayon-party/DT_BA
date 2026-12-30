# Weather app

The weather model for any digital twin. This folder holds the API; the app window comes next.
The weather scripts in the folder above are not changed: the API runs them and reads their files.

| File | What it does |
|---|---|
| `model.py` | All the work: sites, scenarios, statistics, weather for a twin |
| `api.py` | The web API on top of `model.py` |
| `tests/` | `test_api.py`, and `make_test_data.py` for made-up ERA5 files |
| `local/` | Made while running: twins, scenario names, cached numbers. Not in git |

## Start

Use the Python environment of the weather scripts.

```
pip install -r weather/app/requirements.txt
python weather/app/api.py
```

Then open http://localhost:8100/docs to see and try every call.

## What it can do

| Call | What it gives |
|---|---|
| `GET /sites` | Sites with their real weather numbers. Never names or coordinates |
| `GET /sites/{site}/storms` | Real typhoons near the site, 2000-2025 |
| `POST /sites/check`, `POST /sites` | Check the files of a new site, then add it |
| `GET /sites/{site}/scenarios` | Scenarios on disk, also those made without the app (v4, shift50b ...) |
| `POST /sites/{site}/scenarios` | Make a scenario. `?preview=true` makes 20 years |
| `GET /sites/{site}/scenarios/{scenario}/years/{year}` | Worst level of each day, and the storms |
| `GET /sites/{site}/compare?scenario=v4:1&scenario=v4:1.1` | Scenarios beside the real weather |
| `GET /weather` | Any piece of weather, as JSON or CSV |
| `GET, POST, PUT, DELETE /twins` | Twins and their settings |
| `POST /twins/{twin}/send`, `POST /twins/{twin}/files` | Send weather to a twin, or save it in `export/` |
| `GET /twins/{twin}/weather` | For the twin: collect what was sent |
| `GET /jobs/{job}` | How slow work is going (new scenario, new site, full export) |

Example, one week for a twin with 30-minute steps in UTC+9:

```
http://localhost:8100/weather?site=A&scenario=v4&strength=1&year=2&start=09-14&hours=168&step_minutes=30&utc_offset=9
```

## Good to know

- **Time:** the model runs in UTC, hourly, with 8760 hours a year (no 29 February). `start` is in the twin's time zone.
  A piece that runs past the end of the year is cut there, and `cut` is then `true`.
- **Time step:** shorter than an hour repeats the hour's values; longer takes the worst value.
- **Levels:** the limits of `weather_config.py`, unless a twin has its own.
- **`scenario=real`** gives the real years 2000-2025.
- **New sites** need every hour of 2000-2025, because `weather_storms.py` uses those years. The ERA5 files are copied to
  `data/<site>/`, and the site is added to `sites.json`. If a step fails, both are undone.
- **Nothing is overwritten**, except the app's own last preview.
- **Private:** by default only this computer can reach the API. With `--host 0.0.0.0` others on the network can read weather, but
  only this computer can change things.

## Tests

```
python -m pytest weather/app/tests
```

They use a temporary folder with made-up numbers, not the real sites.
