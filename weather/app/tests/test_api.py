"""Tests of the weather API on a temporary weather folder with made-up numbers. The real sites are never touched."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="weather_test_"))
for f in APP.parent.glob("weather_*.py"):
    shutil.copy(f, TMP)
os.environ["WEATHER_DIR"], os.environ["WEATHER_APP_LOCAL"] = str(TMP), str(TMP / "local")

SITE = dict(description="test sea", name="PRIVATE-NAME", era5=dict(lat=-61.5, lon=-163.5), buoys=[dict(id="98765")],
            splits=dict(train="2000-2017", valid="2018-2021", test="2022-2025"))
(TMP / "sites.json").write_text(json.dumps(dict(sites=dict(T=SITE))))
(TMP / "data" / "T").mkdir(parents=True)
(TMP / "results" / "T").mkdir(parents=True)
(TMP / "data" / "ibtracs.WP.list.v04r01.csv").write_text("SID\n")
rng = np.random.default_rng(1)
t = pd.date_range("2000-01-01", "2025-12-31 23:00", freq="h")
pd.DataFrame(dict(wind=rng.uniform(0, 40, len(t)), gust=rng.uniform(0, 50, len(t)), hs=rng.uniform(0, 4, len(t))), index=t).to_csv(TMP / "data/T/weather.csv")
ARR = np.zeros((3, 8760, 3), dtype=np.float32) + [10, 15, 1]
ARR[1, 4990:5011] = [36, 48, 3.5]
np.save(TMP / "data/T/storm_scenario_v4_x1.npy", ARR.reshape(-1, 3).astype(np.float32))
pd.DataFrame([dict(year=1, storm="TEST 2001", hour_of_year=5000, time_shift_days=0, track_shift_east_km=0.0, track_shift_north_km=0.0)]
             ).to_csv(TMP / "data/T/storm_log_v4.csv", index=False)
np.save(TMP / "data/T/storm_scenario_calm_x1.npy", ARR[:1].reshape(-1, 3))
(TMP / "data/T/storm_log_calm.csv").write_text("\n")
pd.DataFrame([dict(storm="TEST 2001", closest_approach="2001-07-28 08:00:00", km_at_closest=50, model_peak_wind_kt=40.0, era5_peak_wind_kt=36.0,
                   era5_peak_gust_kt=48.0, era5_peak_hs_m=3.5, vmax_kt=80, in_train=True, in_pool=True)]).to_csv(TMP / "results/T/storm_pool_v4.csv", index=False)

sys.path.insert(0, str(APP))
from fastapi.testclient import TestClient          # noqa: E402

import api                                          # noqa: E402

c = TestClient(api.app)
V4 = dict(site="T", scenario="v4", year=1)


def test_site_numbers_and_privacy():
    s = c.get("/sites").json()[0]
    assert s["ready"] and s["storms_per_year"] == round(1 / 18, 2) and abs(sum(s["real_weather"]["level_share_pct"]) - 100) < 0.05
    text = "".join(c.get(u).text for u in ("/sites", "/sites/T", "/sites/T/storms", "/sites/T/scenarios"))
    assert not any(x in text for x in ("PRIVATE-NAME", "98765", "-61.5", "-163.5", "61.5", "163.5", "latitude", "era5\""))


def test_storm_week_in_the_twins_time():
    r = c.get("/weather", params=dict(V4, start="07-28", hours=48, step_minutes=30, utc_offset=9)).json()
    w = r["weather"]
    assert len(w) == 96 and w[0]["local"] == "07-28 00:00" and w[0]["utc"] == "07-27 15:00"
    first = next(x for x in w if x["level"] == 3)                       # hour 4990 = 27 July 22:00 UTC
    assert (first["utc"], first["local"], first["step"]) == ("07-27 22:00", "07-28 07:00", 14)
    s = r["storms"][0]
    assert s["closest_utc"] == "07-28 08:00" and w[s["closest_step"]]["utc"] == s["closest_utc"] and s["max_level"] == 3


def test_long_steps_take_the_worst_hour():
    r = c.get("/weather", params=dict(V4, start="07-27 18:00", hours=6, step_minutes=360)).json()
    assert [x["level"] for x in r["weather"]] == [3] and r["weather"][0]["wind_kt"] == 36.0


def test_year_ends_are_cut():
    r = c.get("/weather", params=dict(V4, start="12-31", hours=48)).json()
    assert r["cut"] and r["hours"] == 24
    r = c.get("/weather", params=dict(V4, start="01-01", hours=24, utc_offset=9)).json()
    assert r["cut"] and r["hours"] == 15 and r["weather"][0]["local"] == "01-01 09:00"


def test_year_view_and_scenario_without_storms():
    r = c.get("/sites/T/scenarios/v4/years/1").json()
    assert len(r["daily_level"]) == 365 and r["daily_level"][208] == 3 and sum(x > 0 for x in r["daily_level"]) == 2
    r = c.get("/sites/T/scenarios/calm/years/0").json()
    assert r["storms"] == [] and max(r["daily_level"]) == 0


def test_compare():
    rows = c.get("/sites/T/compare", params=dict(scenario=["v4:1"])).json()
    assert rows[0]["scenario"] == "real" and rows[1]["worst_year"] == dict(wind_kt=36.0, gust_kt=48.0, hs_m=3.5)
    assert rows[1]["level3_spells_per_year"] == 0.3 and rows[1]["typical_year"]["wind_kt"] == 10.0


def test_twin_gets_its_own_step_zone_and_limits():
    lim = dict(wind_kt=[5, None, 35], gust_kt=[None] * 3, hs_m=[None] * 3)
    t = c.post("/twins", json=dict(name="Test twin", step_minutes=20, utc_offset=1, limits=lim)).json()
    assert c.get("/twins/test-twin/weather").status_code == 404
    sent = c.post("/twins/test-twin/send", json=dict(V4, start="07-28", hours=24)).json()
    got = c.get("/twins/test-twin/weather").json()
    assert t["twin"] == "test-twin" and sent["steps"] == len(got["weather"]) == 72 and {x["level"] for x in got["weather"]} == {1, 3}
    a = c.post("/twins/test-twin/files", json=dict(V4, start="07-28", hours=24)).json()["files"]
    b = c.post("/twins/test-twin/files", json=dict(V4, start="07-28", hours=24)).json()["files"]
    assert a != b and all((TMP / f).exists() for f in a + b)
    assert c.delete("/twins/test-twin").status_code == 204


def test_bad_requests_say_why():
    for r in (c.get("/sites/X"), c.get("/weather", params=dict(V4, year=9)), c.get("/weather", params=dict(V4, start="02-29")),
              c.get("/weather", params=dict(V4, scenario="../v4")), c.get("/weather", params=dict(V4, step_minutes=7)),
              c.post("/sites/T/scenarios", json=dict(storms="named")), c.post("/sites", json=dict(label="T", latitude=1, longitude=1, wind_file="a", wave_file="b")),
              c.post("/twins", json=dict(name="x", limits=dict(wind_kt=[30, 20, 10], gust_kt=[None] * 3, hs_m=[None] * 3)))):
        assert 400 <= r.status_code < 500 and r.json()["error"]


def test_buoy_files_and_saved_settings():
    import model as m
    good, bad = TMP / "12345_2020.csv", TMP / "notes.csv"
    good.write_text("time_kst,time_utc,wind\n")
    bad.write_text("x\n")
    assert m.check_buoys([good]) == ["12345"]
    try:
        m.check_buoys([bad])
        raise AssertionError("a wrong file was accepted")
    except m.ModelError:
        pass
    m.draft("T", dict(years=7))
    assert m.draft("T") == dict(years=7)
    rows = m.compare("T", [("v4", 1.0)])
    assert m.save_table("T", rows) != m.save_table("T", rows)


def test_delete_a_site_and_put_it_back():
    before = (TMP / "sites.json").read_text()
    entry = dict(SITE, description="hand made", data_dir="data/T", series_csv="data/T/weather.csv", results_dir="results/T")
    d = json.loads(before)
    d["sites"].update(H=entry, N=SITE)                                   # H: set up by hand; N: laid out as the app does it
    (TMP / "sites.json").write_text(json.dumps(d))
    for x in ("data/N", "results/N"):
        (TMP / x).mkdir(parents=True)
        (TMP / x / "file.txt").write_text("x")
    assert c.delete("/sites/H?files=true").status_code == 400           # files of a hand-made site always stay
    assert c.delete("/sites/H").status_code == 204 and c.get("/sites/H").status_code == 404
    assert (TMP / "data/T/weather.csv").exists()
    assert c.post("/sites/H/restore").status_code == 200 and json.loads((TMP / "sites.json").read_text())["sites"]["H"] == entry
    assert c.delete("/sites/N?files=true").status_code == 204
    assert not (TMP / "data/N").exists() and not (TMP / "results/N").exists() and c.post("/sites/N/restore").status_code == 404
    assert c.get("/sites/T").status_code == 200 and (TMP / "data/T/weather.csv").exists()
    (TMP / "sites.json").write_text(before)


def test_real_years_name_their_typhoons():
    ep = api.m.episode("T", "real", year=2001, start="07-26", hours=168, step_minutes=30, utc_offset=9)
    assert [s["storm"] for s in ep["storms"]] == ["TEST 2001"] and ep["storms"][0]["closest_local"] == "07-28 17:00"
