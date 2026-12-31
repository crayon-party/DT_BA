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
import urllib.request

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
