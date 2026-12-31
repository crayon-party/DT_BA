"""Weather model engine: everything the API (and later the app window) needs, in plain functions.

It never changes the weather scripts. It runs them as they are (weather_05_series.py, weather_storms.py,
weather_export.py) and reads the files they write. Two ideas to know:

  site      one entry of sites.json. Names, coordinates and buoy numbers stay in that file: nothing in this module
            returns them.
  scenario  one run of weather_storms.py, known by its tag (v4, shift50b ...) and its strength (1, 1.1, 1.2 ...).
            The tag "default" means files without a tag. "real" is the real ERA5 weather.
"""
import atexit
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("WEATHER_DIR", APP.parent)).resolve()        # the weather folder
LOCAL = Path(os.environ.get("WEATHER_APP_LOCAL", APP / "local")).resolve()   # the app's own notes, not in git
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import weather_config as cfg            # noqa: E402
import weather_export as wex            # noqa: E402
import weather_sites as ws              # noqa: E402

HOURS = 8760                            # a model year: 29 February is left out
FIRST, LAST = 2000, 2025                # weather_storms.py needs exactly these years
TRACKS = ROOT / "data" / "ibtracs.WP.list.v04r01.csv"
PREVIEW_TAG = "preview"
PREVIEW_YEARS = 20
STEPS = (5, 10, 15, 20, 30, 60, 120, 180, 360)
_lock = threading.RLock()


class ModelError(Exception):
    """A problem the person can fix. `status` is the HTTP status the API answers with."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------------------------------------ small helpers
def _read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:40]


def default_limits():
    return wex.limits()                 # {"wind_kt": [..3], "gust_kt": [..3], "hs_m": [..3]}, None = switched off


def levels(w, g, h, limits=None):
    """Weather level 0-3. The model's own limits, or a twin's."""
    if not limits:
        return cfg.to_level(w, g, h)
    lv = np.zeros(np.shape(w), dtype=int)
    for k in (1, 2, 3):
        hit = np.zeros(np.shape(w), dtype=bool)
        for x, key in ((w, "wind_kt"), (g, "gust_kt"), (h, "hs_m")):
            lim = limits[key][k - 1]
            if lim is not None:
                hit |= np.asarray(x) >= lim
        lv[hit] = k
    return lv


def check_limits(limits):
    if limits is None:
        return None
    out = {}
    for key in ("wind_kt", "gust_kt", "hs_m"):
        v = limits.get(key)
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            raise ModelError(f"limits.{key} needs three values (levels 1, 2, 3); use null to switch one off")
        v = [None if x is None else float(x) for x in v]
        on = [x for x in v if x is not None]
        if any(x <= 0 for x in on) or on != sorted(on):
            raise ModelError(f"limits.{key} must be above 0 and go up from level 1 to level 3")
        out[key] = v
    return out


def hour_label(hour):
    """Hour of the model year -> 'MM-DD HH:MM' (a year without 29 February)."""
    return (datetime(2001, 1, 1) + timedelta(hours=float(hour))).strftime("%m-%d %H:%M")


def parse_start(text):
    """'MM-DD' or 'MM-DD HH:MM' -> hour of the model year."""
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            d = datetime.strptime("2001-" + text.strip(), fmt)
            return int((d - datetime(2001, 1, 1)).total_seconds() // 3600)
        except ValueError:
            pass
    raise ModelError("start must look like 09-14 or 09-14 06:00 (29 February is not in the model year)")


# ------------------------------------------------------------------------------------------------ sites
def _sites_file():
    return ROOT / "sites.json"


def site_labels():
    return list(_read_json(_sites_file(), {}).get("sites", {}))


def load_site(label):
    if label not in site_labels():
        raise ModelError(f"site '{label}' is not set up", 404)
    return ws.load_site(label, _sites_file())


_series = OrderedDict()


def series(site):
    """The site's hourly series (wind, gust, hs). The two sites used last stay in memory."""
    p = site.series_csv
    if not p.exists():
        raise ModelError(f"site {site.label} has no hourly series yet", 409)
    key = (str(p), p.stat().st_mtime_ns)
    with _lock:
        if key not in _series:
            _series[key] = pd.read_csv(p, index_col=0, parse_dates=True, usecols=lambda c: c in ("wind", "gust", "hs")
                                       or c.startswith("Unnamed") or c in ("time", "valid_time"))[["wind", "gust", "hs"]]
            while len(_series) > 2:
                _series.popitem(last=False)
        _series.move_to_end(key)
        return _series[key]


def real_years(site, y0, y1):
    """Real weather, shape (years, 8760, 3), 29 February left out."""
    d = series(site)[str(y0):str(y1)]
    d = d[~((d.index.month == 2) & (d.index.day == 29))]
    if len(d) != (y1 - y0 + 1) * HOURS:
        raise ModelError(f"site {site.label}: hours are missing in {y0}-{y1}", 409)
    return d.values.reshape(y1 - y0 + 1, HOURS, 3)


def _pool_file(site):
    names = ["storm_pool_app.csv", "storm_pool_v4.csv", "storm_pool.csv"]
    have = [site.results_dir / n for n in names if (site.results_dir / n).exists()]
    return (have or sorted(site.results_dir.glob("storm_pool*.csv")) or [None])[0]


def _real_storm_log(site):
    """The real typhoons as (year, storm, hour of the model year), or None if the site has no storm list."""
    p = _pool_file(site)
    if p is None:
        return None
    d = pd.read_csv(p)
    t = pd.to_datetime(d.closest_approach)
    d, t = d[~((t.dt.month == 2) & (t.dt.day == 29))], t[~((t.dt.month == 2) & (t.dt.day == 29))]
    day = t.dt.dayofyear - (t.dt.is_leap_year & (t.dt.month > 2)).astype(int)
    return pd.DataFrame(dict(year=t.dt.year, storm=d.storm, hour_of_year=(day - 1) * 24 + t.dt.hour))


def storms(label):
    """The typhoons that passed near the site in 2000-2025, strongest wind first."""
    site = load_site(label)
    p = _pool_file(site)
    if p is None:
        raise ModelError(f"site {label} has no storm list yet", 409)
    d = pd.read_csv(p).sort_values("era5_peak_wind_kt", ascending=False)
    num = lambda x: None if pd.isna(x) else float(x)            # noqa: E731
    return [dict(storm=r.storm, closest=str(r.closest_approach)[:16], km=num(r.km_at_closest), wind_kt=num(r.era5_peak_wind_kt),
                 gust_kt=num(r.era5_peak_gust_kt), hs_m=num(r.era5_peak_hs_m), in_build_years=bool(r.in_train),
                 usable=bool(num(r.model_peak_wind_kt))) for r in d.itertuples()]


def _spells(flag):
    """Number of runs of True, year by year (flag has shape years x hours)."""
    f = np.asarray(flag, dtype=np.int8)
    return int((np.diff(np.c_[np.zeros(len(f), np.int8), f], axis=1) == 1).sum())


def _stats(arr):
    """One line of numbers for a set of years, shape (years, 8760, 3)."""
    n = arr.shape[0]
    count, spells, ann = np.zeros(4), 0, []
    for a in range(0, n, 50):
        blk = np.asarray(arr[a:a + 50], dtype=float)
        lv = cfg.to_level(blk[..., 0], blk[..., 1], blk[..., 2])
        count += np.bincount(lv.ravel(), minlength=4)
        spells += _spells(lv >= 3)
        ann.append(blk.max(axis=1))
    ann = np.concatenate(ann)
    three = lambda v: dict(wind_kt=round(float(v[0]), 1), gust_kt=round(float(v[1]), 1), hs_m=round(float(v[2]), 2))   # noqa: E731
    return dict(years=n, level_share_pct=[round(float(x), 2) for x in count / count.sum() * 100],
                level3_spells_per_year=round(spells / n, 1), typical_year=three(np.median(ann, axis=0)), worst_year=three(ann.max(axis=0)))


def _cached(name, source, make):
    """Keep slow statistics in local/cache until their source file changes."""
    st = source.stat()
    stamp = [st.st_mtime_ns, st.st_size, default_limits()]
    p = LOCAL / "cache" / f"{name}.json"
    old = _read_json(p, None)
    if old and old["stamp"] == stamp:
        return old["data"]
    data = make()
    _write_json(p, dict(stamp=stamp, data=data))
    return data


def _real_stats(site):
    y0, y1 = site.train
    return _cached(f"{site.label}_real_{y0}_{y1}", site.series_csv, lambda: _stats(real_years(site, y0, y1)))


def site_info(label, numbers=True):
    site = load_site(label)
    files = dict(wind_and_gust=site.sfc_file.exists(), waves=site.wav_file.exists(), hourly_series=site.series_csv.exists(),
                 typhoon_tracks=TRACKS.exists(), storm_list=_pool_file(site) is not None)
    out = dict(site=label, description=site.description, ready=files["hourly_series"] and files["typhoon_tracks"], files=files,
               years=dict(build=list(site.train), validate=list(site.valid), test=list(site.test)), limits=default_limits())
    if numbers and files["hourly_series"]:
        out["real_weather"] = _real_stats(site)
        if files["storm_list"]:
            n = sum(s["in_build_years"] for s in storms(label))
            out["storms_per_year"] = round(n / (site.train[1] - site.train[0] + 1), 2)
    return out


# ------------------------------------------------------------------------------------------------ scenarios
_NPY = re.compile(r"^storm_scenario(?:_(.+))?_x([0-9.]+)\.npy$")


def _notes_file():
    return LOCAL / "scenarios.json"


def scenarios(label):
    """Every scenario on disk for a site, also those made outside the app."""
    site = load_site(label)
    notes = _read_json(_notes_file(), {}).get(label, {})
    found = {}
    for p in sorted(site.data_dir.glob("storm_scenario*_x*.npy")):
        m = _NPY.match(p.name)
        if not m:
            continue
        tag = m.group(1) or "default"
        n = np.load(p, mmap_mode="r").shape[0] // HOURS
        s = found.setdefault(tag, dict(scenario=tag, name=notes.get(tag, {}).get("name", tag), strengths=[], years=n, made=0.0,
                                       settings=notes.get(tag, {}).get("settings"), preview=tag == PREVIEW_TAG))
        s["strengths"].append(float(m.group(2)))
        s["made"] = max(s["made"], p.stat().st_mtime)
    for s in found.values():
        s["strengths"].sort()
    return sorted(found.values(), key=lambda s: (s["preview"], s["name"].lower()))


class Scenario:
    """One scenario at one strength, opened for reading. scenario='real' gives the real years."""

    def __init__(self, label, scenario, strength=1.0):
        self.site, self.tag, self.strength = load_site(label), scenario, float(strength)
        self.real = scenario == "real"
        if self.real:
            self.first, self.last = FIRST, LAST
            self.log, self.window = _real_storm_log(self.site), 48
            return
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", scenario) or ".." in scenario:
            raise ModelError("unknown scenario", 404)
        t = "" if scenario == "default" else f"_{scenario}"
        self.npy = self.site.data_dir / f"storm_scenario{t}_x{self.strength:g}.npy"
        if not self.npy.exists():
            raise ModelError(f"site {label} has no scenario '{scenario}' at strength {self.strength:g}", 404)
        flat = np.load(self.npy, mmap_mode="r")
        self.arr = flat.reshape(-1, HOURS, 3)
        self.first, self.last = 0, self.arr.shape[0] - 1
        try:
            self.log = pd.read_csv(self.site.data_dir / f"storm_log{t}.csv")
        except (FileNotFoundError, pd.errors.EmptyDataError):       # a scenario without storms has an empty log
            self.log = pd.DataFrame(columns=["year", "storm", "hour_of_year", "time_shift_days", "track_shift_east_km", "track_shift_north_km"])
        self.window = 48
        chk = self.site.results_dir / f"storm_check{t}.txt"
        if chk.exists():
            m = re.search(r"window \+-(\d+) h", chk.read_text(encoding="utf-8", errors="replace"))
            self.window = int(m.group(1)) if m else 48

    def year(self, y):
        """(wind, gust, hs) of one year, rounded as in the export files."""
        if not self.first <= y <= self.last:
            raise ModelError(f"year must be {self.first} to {self.last}")
        return wex.rounded(real_years(self.site, y, y)[0] if self.real else self.arr[y])

    def storm_rows(self, y):
        if self.log is None:
            return None
        return self.log[self.log.year == y].assign(year=0).reset_index(drop=True)

    def storm_ids(self, y):
        rows = self.storm_rows(y)
        if rows is None or rows.empty:
            return np.full(HOURS, "", dtype=object)
        return wex.storm_labels(rows, 1, self.window)[0]

    def warnings(self, y, leads=(24, 12, 48), limits=None):
        """The typhoons put into one year, with the times a port would care about (hours of the year, UTC)."""
        rows = self.storm_rows(y)
        if rows is None or rows.empty:
            return []
        w, g, h = self.year(y)
        lv = levels(w, g, h, limits)
        out = []
        for r in rows.sort_values("hour_of_year").itertuples():
            h0 = int(r.hour_of_year)
            idx = np.arange(max(0, h0 - self.window), min(HOURS, h0 + self.window + 1))
            first = lambda k: int(idx[np.argmax(lv[idx] >= k)]) if (lv[idx] >= k).any() else None      # noqa: E731
            out.append(dict(storm=r.storm, closest_hour=h0, closest_utc=hour_label(h0),
                            warnings={str(L): dict(hour=h0 - L, utc=hour_label(h0 - L) if h0 >= L else None) for L in leads},
                            level2_hour=first(2), level3_hour=first(3), level3_utc=None if first(3) is None else hour_label(first(3)),
                            peak_wind_kt=float(w[idx].max()), peak_gust_kt=float(g[idx].max()), peak_hs_m=float(h[idx].max()),
                            max_level=int(lv[idx].max())))
        return out


def year_view(label, scenario, strength, y):
    s = Scenario(label, scenario, strength)
    w, g, h = s.year(y)
    return dict(site=label, scenario=scenario, strength=s.strength, year=y, first_year=s.first, last_year=s.last,
                daily_level=levels(w, g, h).reshape(365, 24).max(axis=1).tolist(), storms=s.warnings(y))


def compare(label, items):
    """The real build years and any scenarios side by side. items: [(tag, strength), ...]"""
    site = load_site(label)
    rows = [dict(scenario="real", name=f"Real, {site.train[0]} to {site.train[1]}", strength=None, **_real_stats(site))]
    names = {s["scenario"]: s["name"] for s in scenarios(label)}
    for tag, k in items:
        if tag == "real":
            continue
        s = Scenario(label, tag, k)
        rows.append(dict(scenario=tag, name=names.get(tag, tag), strength=s.strength,
                         **_cached(f"{label}_{tag}_x{s.strength:g}", s.npy, lambda: _stats(s.arr))))
    return rows


# ------------------------------------------------------------------------------------------------ weather for a twin
def episode(label, scenario, strength=1.0, year=0, start="01-01", hours=168, step_minutes=60, utc_offset=0.0, limits=None):
    """A piece of weather, ready for a twin: its time step, its time zone, its own level limits.

    start is local time in the twin's zone. The model is hourly: a shorter step repeats the hour's values, a longer
    step takes the worst value in it. A piece that runs past either end of the model year is cut there."""
    if step_minutes not in STEPS:
        raise ModelError(f"step_minutes must be one of {', '.join(map(str, STEPS))}")
    if not -12 <= utc_offset <= 14 or utc_offset != int(utc_offset):
        raise ModelError("utc_offset must be a whole number of hours, -12 to 14")
    if not 1 <= hours <= HOURS:
        raise ModelError(f"hours must be 1 to {HOURS}")
    block = max(1, step_minutes // 60)
    if hours % block:
        raise ModelError(f"hours must be a multiple of {block} for this step")
    limits = check_limits(limits)
    s = Scenario(label, scenario, strength)
    a0 = parse_start(start) - int(utc_offset)
    a, b = max(0, a0), min(HOURS, a0 + hours)
    b = a + (b - a) // block * block
    if b <= a:
        raise ModelError("nothing left of this piece inside the model year")
    w, g, h = (x[a:b] for x in s.year(year))
    ids = s.storm_ids(year)[a:b]
    if block > 1:
        w, g, h = (x.reshape(-1, block).max(axis=1) for x in (w, g, h))
        ids = np.array([next((i for i in r if i), "") for r in ids.reshape(-1, block)], dtype=object)
    rep = 1 if step_minutes >= 60 else 60 // step_minutes
    w, g, h, ids = (np.repeat(x, rep) for x in (w, g, h, ids))
    lv = levels(w, g, h, limits)
    t = a + np.arange(len(w)) * step_minutes / 60.0
    rows = [dict(step=i, utc=hour_label(t[i]), local=hour_label(t[i] + utc_offset), wind_kt=float(w[i]), gust_kt=float(g[i]),
                 hs_m=float(h[i]), level=int(lv[i]), storm=ids[i]) for i in range(len(w))]
    warn = [x for x in s.warnings(year, limits=limits) if a - 48 <= x["closest_hour"] < b + 48]
    for x in warn:
        x["closest_local"] = hour_label(x["closest_hour"] + utc_offset)
        x["closest_step"] = int((x["closest_hour"] - a) * 60 // step_minutes)
    return dict(format="weather episode v1", site=label, scenario=scenario, strength=None if s.real else s.strength, year=year,
                start_local=rows[0]["local"], start_utc=rows[0]["utc"], hours=b - a, cut=(a, b) != (a0, a0 + hours),
                step_minutes=step_minutes, utc_offset=utc_offset, units=dict(wind_kt="knots, 10 m", gust_kt="knots, 10 m", hs_m="metres"),
                limits=limits or default_limits(), steps=len(rows), weather=rows, storms=warn)


def rows_csv(rows):
    f = io.StringIO()
    if rows:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return f.getvalue()


def save_episode(ep):
    """Write a piece of weather to export/<site>/. Existing files are never replaced."""
    out = ROOT / "export" / ep["site"]
    out.mkdir(parents=True, exist_ok=True)
    k = "" if ep["strength"] is None else f"_x{ep['strength']:g}"
    base = f"episode_{ep['site']}_{ep['scenario']}{k}_y{ep['year']}_{ep['start_local'][:5]}_{ep['hours']}h"
    name, n = base, 2
    while (out / f"{name}.csv").exists() or (out / f"{name}.json").exists():
        name, n = f"{base}_{n}", n + 1
    (out / f"{name}.csv").write_text(rows_csv(ep["weather"]), encoding="utf-8")
    (out / f"{name}.json").write_text(json.dumps({k: v for k, v in ep.items() if k != "weather"}, indent=2), encoding="utf-8")
    return [f"export/{ep['site']}/{name}.csv", f"export/{ep['site']}/{name}.json"]


# ------------------------------------------------------------------------------------------------ jobs (the slow work)
class Job:
    def __init__(self, kind, site, work):
        self.id, self.kind, self.site, self.work = uuid.uuid4().hex[:10], kind, site, work
        self.status, self.step, self.error, self.result = "waiting", "Waiting", None, None
        self.lines, self.proc, self.cancelled = [], None, False
        self.created, self.started, self.ended = time.time(), None, None

    def run_script(self, step, script, *args):
        """Run one of the weather scripts, unchanged, and keep what it prints."""
        self.step = step
        with _lock:
            if self.cancelled:
                raise ModelError("cancelled")
            self.proc = subprocess.Popen([sys.executable, str(ROOT / script), *args], cwd=ROOT, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
        for line in self.proc.stdout:
            self.lines = (self.lines + [line.rstrip()])[-400:]
        code = self.proc.wait()
        self.proc = None
        if self.cancelled:
            raise ModelError("cancelled")
        if code:
            last = next((x for x in reversed(self.lines) if x.strip()), "no message")
            raise ModelError(f"{script} stopped: {last}")

    def info(self):
        end = self.ended or time.time()
        return dict(job=self.id, kind=self.kind, site=self.site, status=self.status, step=self.step, error=self.error, result=self.result,
                    seconds=round(end - self.started, 1) if self.started else 0, output=self.lines[-15:])


class Jobs:
    """One job at a time: the scripts use a lot of memory."""

    def __init__(self):
        self.all, self.turn = OrderedDict(), threading.Lock()

    def add(self, job):
        with _lock:
            self.all[job.id] = job
            for old in [j for j in self.all.values() if j.ended][:-30]:
                del self.all[old.id]
        threading.Thread(target=self._go, args=(job,), daemon=True).start()
        return job.info()

    def _go(self, job):
        with self.turn:
            try:
                if job.cancelled:
                    raise ModelError("cancelled")
                job.status, job.started = "running", time.time()
                job.result = job.work(job)
                job.status, job.step = "done", "Done"
            except Exception as e:                                          # the thread must never die silently
                job.status, job.error = ("cancelled" if job.cancelled else "failed"), str(e)
            job.ended = time.time()

    def get(self, job_id):
        if job_id not in self.all:
            raise ModelError("no such job", 404)
        return self.all[job_id]

    def cancel(self, job_id):
        job = self.get(job_id)
        with _lock:
            if not job.ended:
                job.cancelled = True
                if job.proc:
                    job.proc.terminate()
        return job.info()


jobs = Jobs()
atexit.register(lambda: [jobs.cancel(j.id) for j in list(jobs.all.values()) if not j.ended])     # no script is left running


# ------------------------------------------------------------------------------------------------ run a scenario
def _free_tag(site, name):
    base = slug(name)
    if not base:
        raise ModelError("give the scenario a name with letters or numbers")
    if base in ("real", "default", "app", PREVIEW_TAG):
        base += "-scenario"
    busy = {s["scenario"] for s in scenarios(site.label)} | {j.result_tag for j in jobs.all.values() if not j.ended and hasattr(j, "result_tag")}
    tag, n = base, 2
    while tag in busy or (site.data_dir / f"storm_log_{tag}.csv").exists():
        tag, n = f"{base}-{n}", n + 1
    return tag


def scenario_args(label, s):
    """Settings -> the options of weather_storms.py."""
    a = ["--years", str(s["years"]), "--seed", str(s["seed"]), f"--intensity={s['strength']:g}", "--background", s["background"],
         f"--shift-km={s['move_east_km']:g},{s['move_north_km']:g}", f"--shift-sd-km={s['random_move_km']:g}",
         "--date-jitter-days", str(s["date_shift_days"]), f"--rmax-scale={s['radius_scale']:g}", f"--hs-exponent={s['wave_growth']:g}"]
    mode = s["storms"]
    if mode == "observed":
        a.append(f"--rate-scale={s['rate_scale']:g}")
    elif mode == "none":
        a.append("--rate-scale=0")
    elif mode == "fixed":
        a += ["--n-storms", str(s["storms_per_year"])]
    else:
        if not s["named"]:
            raise ModelError("pick at least one storm")
        ok = {x["storm"] for x in storms(label) if x["usable"]}
        bad = [n for n in s["named"] if n not in ok]
        if bad:
            raise ModelError("not usable at this site: " + ", ".join(bad))
        a += ["--storms", ",".join(":".join(n.rsplit(" ", 1)) for n in s["named"]), "--n-storms", str(s["storms_per_year"])]
    return a


def run_scenario(label, settings, preview=False):
    site = load_site(label)
    if not site.series_csv.exists() or not TRACKS.exists():
        raise ModelError(f"site {label} is not ready: a data file is missing", 409)
    s = dict(settings)
    if preview:
        s["years"] = PREVIEW_YEARS
    args = scenario_args(label, s)
    with _lock:
        tag = PREVIEW_TAG if preview else _free_tag(site, s["name"])
        if not preview:                                                     # two scenarios never show the same name
            used, base, n = {x["name"] for x in scenarios(label)}, s["name"], 2
            while s["name"] in used:
                s["name"], n = f"{base} {n}", n + 1

        def work(job):
            if preview:                                                     # only the app's own last preview
                for p in site.data_dir.glob(f"storm_scenario_{PREVIEW_TAG}_x*.npy"):
                    p.unlink()
            job.run_script(f"Making {s['years']} years", "weather_storms.py", "--site", label, "--tag", tag, *args)
            with _lock:
                notes = _read_json(_notes_file(), {})
                notes.setdefault(label, {})[tag] = dict(name="Preview" if preview else s["name"], settings=s)
                _write_json(_notes_file(), notes)
            return dict(scenario=tag, strength=s["strength"], years=s["years"])

        job = Job("preview" if preview else "scenario", label, work)
        job.result_tag = tag
        return jobs.add(job)


def export_scenario(label, scenario, strength):
    """The full hourly table of a scenario, written by weather_export.py itself."""
    s = Scenario(label, scenario, strength)
    if s.real:
        raise ModelError("export real years as an episode")
    if s.log.empty:
        raise ModelError("weather_export.py cannot write a scenario without storms; save an episode instead")
    tag = [] if scenario == "default" else ["--tag", scenario]
    t = "" if scenario == "default" else f"_{scenario}"
    base = f"{label}{t}_x{s.strength:g}"
    files = [f"weather_{base}.csv.gz", f"warnings_{base}.csv", f"weather_{base}.json"]
    if any((ROOT / "export" / label / f).exists() for f in files):
        raise ModelError("these files are already in the export folder", 409)

    def work(job):
        job.run_script("Writing files", "weather_export.py", "--site", label, *tag, "--intensity", f"{s.strength:g}", "--window", str(s.window))
        return dict(files=[f"export/{label}/{f}" for f in files])
    return jobs.add(Job("export", label, work))


# ------------------------------------------------------------------------------------------------ add a site
def _open_point(path, lat, lon, need, what):
    import xarray as xr
    p = Path(path).expanduser()
    if not p.is_file():
        raise ModelError(f"{what}: file not found")
    try:
        ds = xr.open_dataset(p, engine="h5netcdf")
    except Exception:
        raise ModelError(f"{what}: this is not a NetCDF (.nc) file the model can read")
    with ds:
        miss = [v for v in need if v not in ds]
        if miss:
            raise ModelError(f"{what}: {', '.join(miss)} missing. Is this the right ERA5 file?")
        t = "valid_time" if "valid_time" in ds.coords else "time"
        if t not in ds.coords or "latitude" not in ds.coords or "longitude" not in ds.coords:
            raise ModelError(f"{what}: no time, latitude or longitude in the file")
        try:
            pt = ds[list(need)].sel(latitude=lat, longitude=lon, method="nearest", tolerance=0.01)
        except KeyError:
            raise ModelError(f"{what}: the point is not in this file")
        d = pd.DataFrame({v: np.asarray(pt[v].values, dtype=float).ravel() for v in need}, index=pd.to_datetime(ds[t].values))
    return d[~d.index.duplicated()]


def check_inputs(wind_file, wave_file, lat, lon, tracks_file=None):
    """Look into the files before anything is copied. Raises ModelError with the reason, or returns what was found."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 360) or any(abs(x * 2 - round(x * 2)) > 1e-6 for x in (lat, lon)):
        raise ModelError("latitude and longitude must be in steps of 0.5 degrees")
    if tracks_file:
        p = Path(tracks_file).expanduser()
        if not p.is_file():
            raise ModelError("Typhoon tracks: file not found")
        with p.open(encoding="utf-8", errors="replace") as f:
            head = f.readline().strip().split(",")
        if not {"SID", "ISO_TIME", "LAT", "LON", "TOKYO_WIND", "USA_RMW"} <= set(head):
            raise ModelError("Typhoon tracks: this is not an IBTrACS .csv file")
    elif not TRACKS.exists():
        raise ModelError("Typhoon tracks: add the IBTrACS West Pacific file")
    a = _open_point(wind_file, lat, lon, ("u10", "v10", "fg10"), "Wind and gust")
    b = _open_point(wave_file, lat, lon, ("swh",), "Waves")
    hrs = pd.date_range(f"{FIRST}-01-01", f"{LAST}-12-31 23:00", freq="h")
    sea = b.reindex(hrs).swh.notna()
    if not sea.any() and len(b.index.intersection(hrs)):
        raise ModelError("Waves: no wave data at this point. It is probably on land; pick a point at sea")
    found = int((a.reindex(hrs).notna().all(axis=1) & sea).sum())
    return dict(hours_found=found, hours_needed=len(hrs), point_in_both_files=True, ready=found == len(hrs),
                message=None if found == len(hrs) else f"{len(hrs) - found:,} hours are missing. The model needs every hour of {FIRST} to {LAST}")


_BUOY = re.compile(r"^(\d+)_(\d{4})\.csv$")


def check_buoys(files):
    """Buoy files as made by weather_10_kma_buoy.py: <station>_<year>.csv. Returns the station numbers."""
    stations = []
    for f in files or []:
        p = Path(f).expanduser()
        m = _BUOY.match(p.name)
        if not p.is_file() or not m:
            raise ModelError("Buoy data: pick files named like 12345_2020.csv")
        with p.open(encoding="utf-8", errors="replace") as h:
            if "time_utc" not in h.readline():
                raise ModelError(f"Buoy data: {p.name} is not a buoy file of the weather model")
        if m.group(1) not in stations:
            stations.append(m.group(1))
    return stations


def _years(text, what):
    m = re.fullmatch(r"\s*(\d{4})\s*-\s*(\d{4})\s*", text)
    if not m or not FIRST <= int(m.group(1)) <= int(m.group(2)) <= LAST:
        raise ModelError(f"{what} years must look like 2000-2017, inside {FIRST} to {LAST}")
    return int(m.group(1)), int(m.group(2))


def add_site(label, description, lat, lon, wind_file, wave_file, tracks_file=None, build="2000-2017", validate="2018-2021", test="2022-2025",
             buoy_files=None):
    if not re.fullmatch(r"[A-Za-z0-9-]{1,12}", label):
        raise ModelError("the label can have up to 12 letters, numbers or hyphens")
    if label.lower() in {x.lower() for x in site_labels()}:
        raise ModelError(f"site {label} already exists", 409)
    y = [_years(build, "build"), _years(validate, "validate"), _years(test, "test")]
    if any(p[1] >= q[0] for p, q in zip(sorted(y), sorted(y)[1:])):
        raise ModelError("build, validate and test years must not overlap")
    if y[0][1] - y[0][0] < 9:
        raise ModelError("use at least 10 build years")
    stations = check_buoys(buoy_files)
    folder = ROOT / "data" / label
    if folder.exists():
        back = " It belongs to a deleted site: put that one back, or" if label in deleted_sites() else ";"
        raise ModelError(f"the folder data/{label} already exists.{back} pick another label".replace(".;", ";"), 409)

    def work(job):
        job.step = "Checking the files"
        found = check_inputs(wind_file, wave_file, lat, lon, tracks_file)
        if not found["ready"]:
            raise ModelError(found["message"])
        added = False
        try:
            job.step = "Copying the files"
            folder.mkdir(parents=True)
            shutil.copyfile(Path(wind_file).expanduser(), folder / "era5_sfc.nc")
            shutil.copyfile(Path(wave_file).expanduser(), folder / "era5_wav.nc")
            if tracks_file and not TRACKS.exists():
                shutil.copyfile(Path(tracks_file).expanduser(), TRACKS)
            for f in buoy_files or []:                                      # shared by all sites, so never replaced
                to = ROOT / "data" / "kma_api" / Path(f).name
                to.parent.mkdir(parents=True, exist_ok=True)
                if not to.exists():
                    shutil.copyfile(Path(f).expanduser(), to)
            with _lock:
                d = _read_json(_sites_file(), {"sites": {}})
                if label in d.setdefault("sites", {}):
                    raise ModelError(f"site {label} already exists", 409)
                d["sites"][label] = dict(description=description, name="", era5=dict(lat=lat, lon=lon),
                                         buoys=[dict(id=b, primary=i == 0) for i, b in enumerate(stations)],
                                         splits=dict(train="%d-%d" % y[0], valid="%d-%d" % y[1], test="%d-%d" % y[2]))
                _write_json(_sites_file(), d)
                added = True
            job.run_script("Building the hourly series", "weather_05_series.py", "--site", label)
            job.run_script("Finding the storms", "weather_storms.py", "--site", label, "--pool-only", "--tag", "app")
        except Exception:                                                   # leave nothing half finished behind
            if added:
                with _lock:
                    d = _read_json(_sites_file(), {"sites": {}})
                    d["sites"].pop(label, None)
                    _write_json(_sites_file(), d)
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return dict(site=label)
    return jobs.add(Job("add site", label, work))


def draft(label, settings=None):
    """The scenario settings last saved for a site, before running them. With settings: save them."""
    with _lock:
        d = _read_json(LOCAL / "drafts.json", {})
        if settings is not None:
            d[label] = settings
            _write_json(LOCAL / "drafts.json", d)
        return d.get(label)


def save_table(label, rows):
    """The comparison as a CSV in export/<site>/. Existing files are never replaced."""
    flat = []
    for r in rows:
        x = dict(scenario=r["name"], strength=r["strength"], years=r["years"])
        x.update({f"level{i}_pct": v for i, v in enumerate(r["level_share_pct"])})
        x["level3_spells_per_year"] = r["level3_spells_per_year"]
        for k in ("typical_year", "worst_year"):
            x.update({f"{k}_{a}": b for a, b in r[k].items()})
        flat.append(x)
    out = ROOT / "export" / label
    out.mkdir(parents=True, exist_ok=True)
    name, n = f"compare_{label}.csv", 2
    while (out / name).exists():
        name, n = f"compare_{label}_{n}.csv", n + 1
    (out / name).write_text(rows_csv(flat), encoding="utf-8")
    return f"export/{label}/{name}"


# ------------------------------------------------------------------------------------------------ delete a site
def _own_folders(label, entry):
    """The folders that belong to this site alone, and only for sites laid out as the app does it. Sites set up by hand
    (data/A_long, results/) can share folders with other work, so their files are never touched."""
    if any(k in entry for k in ("data_dir", "series_csv", "results_dir")):
        return []
    return [p for p in (ROOT / "data" / label, ROOT / "results" / label) if p.is_dir()]


def site_files_mb(label):
    """Size of the files that can be deleted with a site; None when they have to stay."""
    entry = _read_json(_sites_file(), {}).get("sites", {}).get(label, {})
    own = _own_folders(label, entry)
    return round(sum(f.stat().st_size for p in own for f in p.rglob("*") if f.is_file()) / 1e6) if own else None


def delete_site(label, files=False):
    """Take a site off the list. Its entry is kept in local/, so it can be put back while its files are there."""
    load_site(label)
    if any(j.site == label and not j.ended for j in jobs.all.values()):
        raise ModelError(f"site {label} is busy. Wait until it is done, or stop it", 409)
    with _lock:
        d = _read_json(_sites_file(), {"sites": {}})
        entry = d["sites"][label]
        own = _own_folders(label, entry)
        if files and not own:
            raise ModelError(f"the files of site {label} were not made by the app, so they stay")
        old = _read_json(LOCAL / "deleted_sites.json", {})
        if files:
            old.pop(label, None)
        else:
            old[label] = entry
        _write_json(LOCAL / "deleted_sites.json", old)
        del d["sites"][label]
        _write_json(_sites_file(), d)
        for name in ("drafts.json", "scenarios.json") if files else ():
            notes = _read_json(LOCAL / name, {})
            if notes.pop(label, None) is not None:
                _write_json(LOCAL / name, notes)
    for p in own if files else []:
        shutil.rmtree(p)


def deleted_sites():
    """Sites that can be put back."""
    return [x for x in _read_json(LOCAL / "deleted_sites.json", {}) if x not in site_labels()]


def restore_site(label):
    with _lock:
        old = _read_json(LOCAL / "deleted_sites.json", {})
        if label not in old:
            raise ModelError(f"site {label} cannot be put back", 404)
        d = _read_json(_sites_file(), {"sites": {}})
        if label in d.setdefault("sites", {}):
            raise ModelError(f"site {label} already exists", 409)
        d["sites"][label] = old.pop(label)
        d["sites"] = dict(sorted(d["sites"].items()))
        _write_json(_sites_file(), d)
        _write_json(LOCAL / "deleted_sites.json", old)


# ------------------------------------------------------------------------------------------------ twins
def _twins_file():
    return LOCAL / "twins.json"


def _twins():
    d = _read_json(_twins_file(), None)
    if d is None:
        d = {"berth-twin": dict(name="Berth twin", step_minutes=30, utc_offset=9, limits=None)}
        _write_json(_twins_file(), d)
    return d


def _twin_view(tid, t):
    seen = t.get("last_picked_up")
    return dict(twin=tid, name=t["name"], step_minutes=t["step_minutes"], utc_offset=t["utc_offset"], limits=t.get("limits") or default_limits(),
                last_sent=t.get("last_sent"), last_picked_up=seen,
                connected=bool(seen and time.time() - seen < 120))


def twins():
    with _lock:
        return [_twin_view(k, v) for k, v in _twins().items()]


def get_twin(tid):
    t = _twins().get(tid)
    if t is None:
        raise ModelError("no such twin", 404)
    return t


def save_twin(name, step_minutes, utc_offset, limits=None, tid=None):
    if step_minutes not in STEPS:
        raise ModelError(f"step_minutes must be one of {', '.join(map(str, STEPS))}")
    if not -12 <= utc_offset <= 14:
        raise ModelError("utc_offset must be -12 to 14")
    limits = check_limits(limits)
    with _lock:
        d = _twins()
        if tid is None:
            tid = slug(name)
            if not tid:
                raise ModelError("give the twin a name")
            if tid in d:
                raise ModelError(f"{name} is already in the list", 409)
        else:
            get_twin(tid)
        d[tid] = {**d.get(tid, {}), **dict(name=name, step_minutes=step_minutes, utc_offset=utc_offset, limits=limits)}
        _write_json(_twins_file(), d)
        return _twin_view(tid, d[tid])


def remove_twin(tid):
    with _lock:
        d = _twins()
        get_twin(tid)
        del d[tid]
        _write_json(_twins_file(), d)
        (LOCAL / "sent" / f"{tid}.json").unlink(missing_ok=True)


def _touch(tid, **kw):
    with _lock:
        d = _twins()
        if tid in d:
            d[tid].update(kw)
            _write_json(_twins_file(), d)


def twin_episode(tid, **what):
    t = get_twin(tid)
    return episode(step_minutes=t["step_minutes"], utc_offset=t["utc_offset"], limits=t.get("limits"), **what)


def send(tid, **what):
    """Put weather ready for a twin. The twin collects it from /twins/<id>/weather."""
    get_twin(tid)
    ep = twin_episode(tid, **what)
    ep["twin"], ep["sent"] = tid, time.time()
    _write_json(LOCAL / "sent" / f"{tid}.json", ep)
    _touch(tid, last_sent=ep["sent"])
    return dict(twin=tid, ready=True, steps=ep["steps"], start_local=ep["start_local"], storms=ep["storms"])


def collect(tid):
    """What a twin gets when it asks for its weather."""
    get_twin(tid)
    ep = _read_json(LOCAL / "sent" / f"{tid}.json", None)
    _touch(tid, last_picked_up=time.time())
    if ep is None:
        raise ModelError("no weather has been sent to this twin yet", 404)
    return ep
