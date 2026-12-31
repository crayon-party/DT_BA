"""
weather_link.py
===============
Collects the weather that was sent to this twin in the weather app (weather/app).

In the app:  Connect > Berth twin > Send to twin.   server.py looks for it by itself (see refresh_weather there).

The twin uses the weather LEVEL (0-3) of every half-hour step. Wind, gust and waves are only shown.
"""

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

APP = os.environ.get("WEATHER_APP", "http://localhost:8100")
FORMAT = "weather episode v1"


class WeatherError(Exception):
    """A message for the person using the twin."""


class NothingThere(WeatherError):
    """The app is closed, or nothing was sent: normal, the twin goes on as it is."""
    app_on = False


def fetch(twin="berth-twin", app=APP, timeout=10):
    try:
        with urllib.request.urlopen(f"{app}/twins/{twin}/weather", timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            nothing = NothingThere(f"No weather is waiting for '{twin}'. Press 'Send to twin' in the weather app first.")
            nothing.app_on = True
            raise nothing
        raise WeatherError(f"The weather app answered with error {e.code}.")
    except (urllib.error.URLError, OSError):
        raise NothingThere(f"The weather app does not answer at {app}. Is it open, with its API on?")
    except ValueError:
        raise WeatherError("The weather app sent something that is not weather.")


def collect(twin="berth-twin", app=APP):
    return check(fetch(twin, app))


def check(ep):
    """The twin counts half-hour steps from midnight, so the weather has to do the same."""
    rows = ep.get("weather") if isinstance(ep, dict) else None
    if not rows or ep.get("format") != FORMAT:
        raise WeatherError(f"This is not a '{FORMAT}'.")
    if ep["step_minutes"] != 30:
        raise WeatherError("The berth twin runs in 30-minute steps. Set Time step to 30 minutes in the weather app and send it again.")
    if not ep["start_local"].endswith(" 00:00"):
        raise WeatherError(f"The weather starts at {ep['start_local']}, but the berth twin starts at midnight. "
                           "Set the twin's Time zone in the weather app, or pick a later start day, and send it again.")
    if any(r["level"] not in (0, 1, 2, 3) for r in rows):
        raise WeatherError("The weather has levels other than 0 to 3.")
    return ep


def levels(ep):
    return [r["level"] for r in ep["weather"]]


def summary(ep):
    lv = levels(ep)
    return {"site": ep["site"], "scenario": ep["scenario"], "strength": ep["strength"], "year": ep["year"],
            "start": ep["start_local"], "hours": len(lv) / 2,
            "hours_at_level": {str(i): lv.count(i) / 2 for i in range(4)},
            "storms": [{k: s.get(k) for k in ("storm", "closest_local", "max_level")} for s in ep.get("storms", [])]}


def now(ep, tick):
    """The weather at a tick, for the screen."""
    r = ep["weather"][min(max(tick, 0), len(ep["weather"]) - 1)]
    return {k: r[k] for k in ("local", "wind_kt", "gust_kt", "hs_m", "level", "storm")}


def peak(ep, tick, hours=24):
    """The strongest wind and highest waves around a tick, for the storm warning."""
    rows = ep["weather"][max(tick - hours * 2, 0):tick + hours * 2 + 1]
    return {k: max(r[k] for r in rows) for k in ("wind_kt", "hs_m")}


# ── Choosing a week from the twin (New scenario > Weather feed) ──────────────

def _ask(path, body=None, app=APP, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(app + path, data, {"Content-Type": "application/json"}), timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            why = json.load(e).get("error")
        except (ValueError, AttributeError):
            why = None
        raise WeatherError(f"The weather app says: {why}" if why else f"The weather app answered with error {e.code}.")
    except (urllib.error.URLError, OSError):
        raise NothingThere("The weather app is not open, or its API is stopped")


def options(twin="berth-twin", app=APP):
    """What can be chosen: the sites, for each the real weather and its scenarios, and the week that was sent last."""
    sites = []
    for s in _ask("/sites", app=app):
        if not s.get("ready"):
            continue
        kinds = [{"scenario": "real", "name": "Real weather", "strength": 1, "first": 2000, "last": 2025}]
        for c in _ask(f"/sites/{urllib.parse.quote(s['site'])}/scenarios", app=app):
            kinds += [{"scenario": c["scenario"], "name": c["name"] + (f" | {k:g}x" if len(c["strengths"]) > 1 or k != 1 else ""),
                       "strength": k, "first": 0, "last": c["years"] - 1} for k in c["strengths"]]
        sites.append({"site": s["site"], "kinds": kinds})
    try:
        last = fetch(twin, app)
        now_ = {"site": last["site"], "scenario": last["scenario"], "strength": last["strength"] or 1, "year": last["year"], "start": last["start_local"][:5]}
    except (WeatherError, KeyError):
        now_ = {}
    return {"sites": sites, "last": now_}


def storms_of(site, scenario, strength, year, twin="berth-twin", app=APP):
    """The typhoons of one year, each with a start date two days before it is closest (in the twin's time zone)."""
    offset = next((t["utc_offset"] for t in _ask("/twins", app=app) if t["twin"] == twin), 0)
    q = urllib.parse.quote
    out = []
    for s in _ask(f"/sites/{q(site)}/scenarios/{q(scenario)}/years/{int(year)}?strength={float(strength):g}", app=app)["storms"]:
        closest = datetime(2001, 1, 1) + timedelta(hours=s["closest_hour"] + offset)
        start = max(closest - timedelta(days=2), datetime(2001, 1, 2))
        out.append({"storm": s["storm"], "closest": f"{closest:%m-%d}", "start": f"{start:%m-%d}", "max_level": s["max_level"]})
    return out


def choose(pick, hours, twin="berth-twin", app=APP):
    """Send the chosen week to this twin, as "Send to twin" in the app does, and collect it."""
    _ask(f"/twins/{twin}/send", {k: pick[k] for k in ("site", "scenario", "strength", "year", "start")} | {"hours": hours}, app)
    return collect(twin, app)
