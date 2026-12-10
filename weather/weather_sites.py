"""Site configuration for the weather model.

One entry per site in sites.json: a public label (A, B, ...), the ERA5 point, the buoys used to
test it, and the year splits. Real names, coordinates and station numbers live ONLY in sites.json,
which is private (keep it out of git and out of the paper). sites.example.json is the publishable
template.

Folder layout (relative to the weather folder), defaults for a site labelled "B":
    data/B/era5_sfc.nc, data/B/era5_wav.nc     ERA5 point files for the site
    data/B/weather.csv                         hourly series: wind (kt), gust (kt), hs (m)
    results/B/                                 everything the scripts write for the site
Buoy files are shared by all sites (a buoy can serve several ports):
    data/kma_api/<stn>_<year>.csv              from weather_10_kma_buoy.py
Any of these can be overridden in sites.json, which is how the first site keeps its existing files.

Use from a script
    import weather_sites as ws
    site = ws.load_site("A")          # or ws.load_site() when only one site is listed
    site.series_csv, site.buoy_ids, site.train, site.results_dir ...

Check the setup (read-only, nothing is created or changed):
    python weather_sites.py            # list sites and which files are present
    python weather_sites.py --site A
"""
import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).parent


@dataclass
class Buoy:
    id: str
    name: str = ""                # private
    type: str = "unclassified"    # sheltered | open | offshore | unclassified
    role: str = "test"            # test | fit | both  (which job it does for this site)
    primary: bool = False         # the main test buoy for the site (nearest); others are checks


@dataclass
class Site:
    label: str
    description: str              # public: coast and exposure only, no place names
    name: str                     # private
    lat: float
    lon: float
    data_dir: Path
    sfc_file: Path
    wav_file: Path
    series_csv: Path
    results_dir: Path
    buoys: list = field(default_factory=list)
    train: tuple = (2000, 2017)
    valid: tuple = (2018, 2021)
    test: tuple = (2022, 2025)

    @property
    def buoy_ids(self):
        return [b.id for b in self.buoys]

    @property
    def buoy_dir(self):
        return HERE / "data" / "kma_api"      # shared by all sites


def _years(s):
    a, b = str(s).split("-")
    return int(a), int(b)


def load_site(label=None, path=None):
    path = Path(path) if path else HERE / "sites.json"
    if not path.exists():
        raise SystemExit(f"{path.name} not found. Copy sites.example.json to sites.json and fill it in.")
    cfg = json.loads(path.read_text())["sites"]
    if label is None:
        if len(cfg) != 1:
            raise SystemExit(f"Several sites configured ({', '.join(cfg)}); pass one, e.g. --site {next(iter(cfg))}")
        label = next(iter(cfg))
    if label not in cfg:
        raise SystemExit(f"Site '{label}' not in {path.name}. Available: {', '.join(cfg)}")
    c = cfg[label]
    data_dir = HERE / c.get("data_dir", f"data/{label}")
    era = c["era5"]
    sp = c.get("splits", {})
    return Site(
        label=label,
        description=c.get("description", ""),
        name=c.get("name", ""),
        lat=float(era["lat"]), lon=float(era["lon"]),
        data_dir=data_dir,
        sfc_file=data_dir / era.get("sfc_file", "era5_sfc.nc"),
        wav_file=data_dir / era.get("wav_file", "era5_wav.nc"),
        series_csv=HERE / c.get("series_csv", f"data/{label}/weather.csv"),
        results_dir=HERE / c.get("results_dir", f"results/{label}"),
        buoys=[Buoy(**b) for b in c.get("buoys", [])],
        train=_years(sp.get("train", "2000-2017")),
        valid=_years(sp.get("valid", "2018-2021")),
        test=_years(sp.get("test", "2022-2025")),
    )


def _check(site):
    def ok(p):
        return "ok     " if Path(p).exists() else "MISSING"
    print(f"Site {site.label}: {site.description}")
    print(f"  ERA5 point      {site.lat}, {site.lon}   (private)")
    print(f"  years           train {site.train}, valid {site.valid}, test {site.test}")
    print(f"  {ok(site.sfc_file)} {site.sfc_file.relative_to(HERE)}")
    print(f"  {ok(site.wav_file)} {site.wav_file.relative_to(HERE)}")
    print(f"  {ok(site.series_csv)} {site.series_csv.relative_to(HERE)}")
    print(f"  results folder  {site.results_dir.relative_to(HERE)}")
    for b in site.buoys:
        n = len(list(site.buoy_dir.glob(f"{b.id}_*.csv"))) if site.buoy_dir.exists() else 0
        print(f"  buoy {b.id}  type={b.type:12s} role={b.role:5s} {'PRIMARY' if b.primary else 'check  '} files={n:3d}  {'ok' if n else 'MISSING'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="List configured sites and check their files (read-only)")
    ap.add_argument("--site", default=None)
    ap.add_argument("--path", default=None, help="config file (default sites.json)")
    a = ap.parse_args()
    p = Path(a.path) if a.path else HERE / "sites.json"
    if not p.exists():
        raise SystemExit(f"{p.name} not found. Copy sites.example.json to sites.json and fill it in.")
    labels = [a.site] if a.site else list(json.loads(p.read_text())["sites"])
    for lb in labels:
        _check(load_site(lb, p))
        print()
