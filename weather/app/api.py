"""Weather API: the weather model for any digital twin.

    python weather/app/api.py                 # http://localhost:8100, docs at http://localhost:8100/docs
    python weather/app/api.py --port 8200

By default only programs on this computer can reach it. With --host 0.0.0.0 other computers on the network can read
weather and collect what was sent to a twin, but only this computer can add sites, run scenarios or change twins.
"""
import argparse
import sys
from enum import Enum
from pathlib import Path
from typing import List, Optional

import uvicorn
from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as m           # noqa: E402

app = FastAPI(title="Weather API", version="1.0", description="Weather for any digital twin, from the weather model.")


@app.exception_handler(m.ModelError)
def _problem(_: Request, e: m.ModelError):
    return JSONResponse(status_code=e.status, content={"error": str(e)})


def this_computer(request: Request):
    """Changes are only allowed from the computer the API runs on."""
    if request.client and request.client.host not in ("127.0.0.1", "::1", "testclient"):
        raise m.ModelError("only the computer running the API can do this", 403)


LOCAL = [Depends(this_computer)]


# ---------------------------------------------------------------------------------------------- what can be sent in
class StormMode(str, Enum):
    observed = "observed"
    fixed = "fixed"
    named = "named"
    none = "none"


class Background(str, Enum):
    masked = "masked"
    asis = "asis"


class ScenarioIn(BaseModel):
    name: str = Field("Observed storms", max_length=60)
    years: int = Field(500, ge=1, le=2000)
    seed: int = Field(42, ge=0, le=2**31 - 2)
    storms: StormMode = Field(StormMode.observed, description="observed: the real rate; fixed: the same number every year; named: only the storms in `named`; none: no storms")
    rate_scale: float = Field(1.0, ge=0, le=5, description="observed only: times the real storms per year")
    storms_per_year: int = Field(1, ge=1, le=20, description="fixed and named only")
    named: List[str] = Field(default_factory=list, description='named only, e.g. ["MAYSAK 2020"]')
    strength: float = Field(1.0, ge=0.5, le=2, description="times the modelled storm wind; 1 = as it was")
    move_north_km: float = Field(0, ge=-300, le=300)
    move_east_km: float = Field(0, ge=-300, le=300)
    random_move_km: float = Field(0, ge=0, le=200, description="each storm's track is also moved at random (standard deviation)")
    date_shift_days: int = Field(0, ge=0, le=60)
    radius_scale: float = Field(1.0, ge=0.3, le=3)
    wave_growth: float = Field(1.5, ge=0.5, le=3)
    background: Background = Field(Background.masked, description="masked: calm weeks without real storms; asis: every week")


class SiteFiles(BaseModel):
    wind_file: str = Field(description="path of the ERA5 surface file on this computer")
    wave_file: str = Field(description="path of the ERA5 wave file")
    tracks_file: Optional[str] = Field(None, description="path of the IBTrACS file; needed only the first time")
    latitude: float
    longitude: float


class SiteIn(SiteFiles):
    label: str
    description: str = Field("", max_length=120)
    build: str = "2000-2017"
    validate_years: str = "2018-2021"
    test: str = "2022-2025"
    buoy_files: List[str] = Field(default_factory=list, description="optional: <station>_<year>.csv from weather_10_kma_buoy.py")


class Limits(BaseModel):
    """Levels 1, 2, 3. null switches one off."""
    wind_kt: List[Optional[float]]
    gust_kt: List[Optional[float]]
    hs_m: List[Optional[float]]


class TwinIn(BaseModel):
    name: str = Field(max_length=40)
    step_minutes: int = 60
    utc_offset: int = 0
    limits: Optional[Limits] = Field(None, description="leave out to use the model's own limits")


class PieceIn(BaseModel):
    site: str
    scenario: str = Field("default", description='a scenario name from /sites/{site}/scenarios, or "real"')
    strength: float = 1.0
    year: int = 0
    start: str = Field("01-01", description="MM-DD or MM-DD HH:MM, in the twin's time zone")
    hours: int = 168


def _piece(p):
    return dict(label=p.site, scenario=p.scenario, strength=p.strength, year=p.year, start=p.start, hours=p.hours)


# ---------------------------------------------------------------------------------------------- general
@app.get("/health", tags=["General"])
def health():
    return dict(status="ok", sites=len(m.site_labels()), typhoon_tracks=m.TRACKS.exists(),
                working=any(j.status in ("running", "waiting") for j in list(m.jobs.all.values())))


# ---------------------------------------------------------------------------------------------- sites
@app.get("/sites", tags=["Sites"])
def list_sites():
    return [m.site_info(x) for x in m.site_labels()]


@app.get("/sites/{site}", tags=["Sites"])
def one_site(site: str):
    return m.site_info(site)


@app.get("/sites/{site}/storms", tags=["Sites"])
def site_storms(site: str):
    """The real typhoons near the site in 2000-2025, strongest first."""
    return m.storms(site)


@app.post("/sites/check", tags=["Sites"], dependencies=LOCAL)
def check_files(f: SiteFiles):
    """Look into the files of a new site. Nothing is copied or changed."""
    return m.check_inputs(f.wind_file, f.wave_file, f.latitude, f.longitude, f.tracks_file)


@app.post("/sites", tags=["Sites"], status_code=202, dependencies=LOCAL)
def add_site(s: SiteIn):
    """Add a site from its files. Returns a job; ask /jobs/{job} how it is going."""
    return m.add_site(s.label, s.description, s.latitude, s.longitude, s.wind_file, s.wave_file, s.tracks_file, s.build, s.validate_years, s.test,
                      s.buoy_files)


@app.delete("/sites/{site}", tags=["Sites"], status_code=204, dependencies=LOCAL)
def delete_site(site: str, files: bool = Query(False, description="also delete its files; only for sites added with the app")):
    """Take a site off the list. Without `files` it can be put back."""
    m.delete_site(site, files)


@app.post("/sites/{site}/restore", tags=["Sites"], dependencies=LOCAL)
def restore_site(site: str):
    """Put a deleted site back."""
    m.restore_site(site)
    return m.site_info(site, numbers=False)


# ---------------------------------------------------------------------------------------------- scenarios
@app.get("/sites/{site}/scenarios", tags=["Scenarios"])
def list_scenarios(site: str):
    return m.scenarios(site)


@app.post("/sites/{site}/scenarios", tags=["Scenarios"], status_code=202, dependencies=LOCAL)
def run_scenario(site: str, s: ScenarioIn, preview: bool = Query(False, description="20 years only; replaces the last preview")):
    """Make a scenario. Returns a job; ask /jobs/{job} how it is going."""
    return m.run_scenario(site, s.model_dump(mode="json"), preview)


@app.post("/sites/{site}/scenarios/{scenario}/export", tags=["Scenarios"], status_code=202, dependencies=LOCAL)
def export_scenario(site: str, scenario: str, strength: float = 1.0):
    """Write every year of a scenario to export/{site}/ (weather_export.py). Returns a job."""
    return m.export_scenario(site, scenario, strength)


@app.get("/sites/{site}/scenarios/{scenario}/years/{year}", tags=["Scenarios"])
def scenario_year(site: str, scenario: str, year: int, strength: float = 1.0):
    """One year at a glance: the worst level of each day (UTC) and the storms in it."""
    return m.year_view(site, scenario, strength, year)


@app.get("/sites/{site}/compare", tags=["Scenarios"])
def compare(site: str, scenario: List[str] = Query([], description="name or name:strength, e.g. v4:1.1; repeat for more")):
    """Scenarios beside the real weather: share of hours per level, a typical year, the worst year."""
    items = []
    for x in scenario:
        tag, _, k = x.partition(":")
        try:
            items.append((tag, float(k or 1)))
        except ValueError:
            raise m.ModelError("write scenarios as name or name:strength")
    return m.compare(site, items)


# ---------------------------------------------------------------------------------------------- weather
@app.get("/weather", tags=["Weather"])
def weather(site: str, scenario: str = "default", strength: float = 1.0, year: int = 0, start: str = "01-01", hours: int = 168,
            step_minutes: int = 60, utc_offset: int = 0, format: str = Query("json", pattern="^(json|csv)$")):
    """Weather for any program: pick the scenario, the year and the piece of it you need."""
    ep = m.episode(site, scenario, strength, year, start, hours, step_minutes, utc_offset)
    return Response(m.rows_csv(ep["weather"]), media_type="text/csv") if format == "csv" else ep


# ---------------------------------------------------------------------------------------------- twins
@app.get("/twins", tags=["Twins"])
def list_twins():
    return m.twins()


@app.post("/twins", tags=["Twins"], status_code=201, dependencies=LOCAL)
def add_twin(t: TwinIn):
    return m.save_twin(**t.model_dump())


@app.put("/twins/{twin}", tags=["Twins"], dependencies=LOCAL)
def change_twin(twin: str, t: TwinIn):
    return m.save_twin(**t.model_dump(), tid=twin)


@app.delete("/twins/{twin}", tags=["Twins"], status_code=204, dependencies=LOCAL)
def remove_twin(twin: str):
    m.remove_twin(twin)


@app.post("/twins/{twin}/send", tags=["Twins"], dependencies=LOCAL)
def send(twin: str, p: PieceIn):
    """Send weather to a twin, in its own time step, time zone and limits."""
    return m.send(twin, **_piece(p))


@app.post("/twins/{twin}/files", tags=["Twins"], status_code=201, dependencies=LOCAL)
def save_files(twin: str, p: PieceIn):
    """The same weather as files in export/{site}/ instead."""
    return dict(files=m.save_episode(m.twin_episode(twin, **_piece(p))))


@app.get("/twins/{twin}/weather", tags=["Twins"])
def collect(twin: str):
    """For the twin: the weather that was last sent to it."""
    return m.collect(twin)


# ---------------------------------------------------------------------------------------------- jobs
@app.get("/jobs", tags=["Jobs"])
def list_jobs():
    return [j.info() for j in list(m.jobs.all.values())]


@app.get("/jobs/{job}", tags=["Jobs"])
def one_job(job: str):
    return m.jobs.get(job).info()


@app.delete("/jobs/{job}", tags=["Jobs"], dependencies=LOCAL)
def cancel_job(job: str):
    return m.jobs.cancel(job)


def protect():
    """Answer only to localhost, so a web page cannot reach the API under another name."""
    if app.middleware_stack is None and not any(x.cls is TrustedHostMiddleware for x in app.user_middleware):
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


def main():
    ap = argparse.ArgumentParser(description="Weather API for any digital twin")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets other computers on the network read weather")
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args()
    if args.host in ("127.0.0.1", "localhost"):
        protect()
    print(f"Weather API on http://localhost:{args.port}   (docs: http://localhost:{args.port}/docs)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
