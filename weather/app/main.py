"""The weather app window. Start it with:  python weather/app/main.py

It also starts the weather API on http://localhost:8100, so twins can collect their weather while the window is open.
"""
import argparse
import socket
import sys
import threading
import time
from pathlib import Path

import flet as ft
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api                      # noqa: E402
import model as m               # noqa: E402
import parts as ui              # noqa: E402
from parts import C, T, btn, drawing, entry, field, gap, line_row, ok, pair, panel, select, seg   # noqa: E402

PORT = 8100
LEVELS = ("Level 0 | Clear", "Level 1 | Light", "Level 2 | Moderate", "Level 3 | Storm")   # the same four names as in the berth twin
TABS = [("Input", "route-import-iec"), ("Sites", "chart"), ("Scenario", "simulation"), ("Results", "wind"), ("Connect", "router")]
MONTHS = [("Jan", 31), ("Feb", 28), ("Mar", 31), ("Apr", 30), ("May", 31), ("Jun", 30), ("Jul", 31), ("Aug", 31), ("Sep", 30), ("Oct", 31), ("Nov", 30), ("Dec", 31)]
LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
ERA5_PAGE = "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries"
IBTRACS_PAGE = "https://www.ncei.noaa.gov/products/international-best-track-archive"
MODES = [("observed", "As observed"), ("fixed", "Fixed number"), ("named", "Named storms"), ("none", "None")]
LENGTHS = [(72, "3 days"), (168, "7 days"), (336, "14 days"), (720, "30 days"), (8760, "Whole year")]
ZONES = [(z, f"UTC{z:+d}" if z else "UTC") for z in range(-12, 15)]
STEP_NAMES = {5: "5 minutes", 10: "10 minutes", 15: "15 minutes", 20: "20 minutes", 30: "30 minutes", 60: "1 hour", 120: "2 hours", 180: "3 hours", 360: "6 hours"}


def day_text(day, long=False):
    """Day of the model year (0-364) -> '14 Sep' or '14 September'."""
    for (name, n), full in zip(MONTHS, LONG):
        if day < n:
            return f"{day + 1} {full if long else name}"
        day -= n


def when(hour):
    return f"{day_text(int(hour) // 24)} {int(hour) % 24:02d}:00"


def nice(md_hm):
    """'09-17 22:00' -> '17 Sep 22:00'"""
    return f"{int(md_hm[3:5])} {MONTHS[int(md_hm[:2]) - 1][0]} {md_hm[6:]}"


def clean(d):
    return {k: v for k, v in d.items() if v not in (None, "")}


class ApiServer:
    """The web API, running beside the window."""

    def __init__(self):
        self.server = None
        self.problem = None

    @property
    def on(self):
        return bool(self.server and self.server.started and not self.server.should_exit)

    def start(self):
        self.problem = None
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", PORT)) == 0:
                self.problem = f"Port {PORT} is already in use. Is the API open in another window?"
                return
        api.protect()
        self.server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=PORT, log_level="warning"))
        threading.Thread(target=self.server.run, daemon=True).start()
        for _ in range(50):
            if self.server.started:
                return
            time.sleep(0.1)

    def stop(self):
        if self.server:
            self.server.should_exit = True


server = ApiServer()


class Window:
    def __init__(self, page: ft.Page):
        self.page = page
        notes = m._read_json(m.LOCAL / "window.json", {})
        self.palette = "Day"                                            # always opens in Day; Dusk and Night are one click away
        labels = m.site_labels()
        self.site = notes.get("site") if notes.get("site") in labels else (labels[0] if labels else None)
        self.tab = "Sites" if labels else "Input"
        self.info, self.info_error = {}, {}                             # site numbers, loaded in the background
        self.all_storms = False
        self.job = None                                                 # the job this window is waiting for
        self.new = self.empty_site()
        self.check, self.checking = None, 0
        self.sc, self.more = None, False                                # scenario settings
        self.res = dict(view="Week", tag=None, k=1.0, year=0, day=None)
        self.res_data, self.res_turn = None, 0
        self.cmp, self.cmp_stats, self.cmp_busy = None, {}, False
        self.twin = None
        self.piece = dict(site=None, tag=None, k=1.0, year="0", start="1 Jun", hours=168)
        self.piece_data = None
        self.dialog = self.note = None
        ui.use_palette(self.palette)
        page.title = "Weather model"
        page.fonts = ui.FONTS
        page.padding = 0
        page.window.width, page.window.height = 1080, 670
        page.window.min_width, page.window.min_height = 1000, 640
        self.root = ft.Container(expand=True)
        page.add(self.root)
        self.show()
        self.load_sites()

    # -------------------------------------------------------------------------------------------- basics
    def show(self, tab=None):
        """Draw the whole window again."""
        if tab:
            self.tab = tab
        body = getattr(self, "tab_" + self.tab.lower())()
        self.page.theme_mode = ft.ThemeMode.LIGHT if self.palette == "Day" else ft.ThemeMode.DARK
        self.page.theme = self.page.dark_theme = ft.Theme(font_family="NS4", color_scheme_seed=C["sel"])
        self.page.bgcolor = C["bg"]
        self.root.bgcolor = C["bg"]
        self.root.content = ft.Row([self.side_bar(), ft.Container(body, expand=True, padding=ft.Padding.only(left=16, right=16, top=14, bottom=16))], spacing=0,
                                   vertical_alignment=ft.CrossAxisAlignment.STRETCH)
        self.page.update()

    def say(self, text, bad=False):
        text = text[:1].upper() + text[1:]
        if self.dialog:
            self.note.value, self.note.style.color, self.note.visible = text, C["bad" if bad else "ok"], True
            self.note.update()
            return
        self.page.show_dialog(ft.SnackBar(ft.Text(text, style=ft.TextStyle(size=14, font_family="NS6", color="#ffffff" if bad else C["on_sel"], letter_spacing=0)), bgcolor="#b3261e" if bad else C["sel"], duration=6000 if bad else 4000))

    def safe(self, work, *a):
        """Do something; show the reason if the model refuses."""
        try:
            return work(*a)
        except m.ModelError as e:
            self.say(str(e), bad=True)

    def background(self, work):
        def run():
            try:
                work()
            except m.ModelError as e:
                self.say(str(e), bad=True)
        self.page.run_thread(run)

    def remember(self):
        m._write_json(m.LOCAL / "window.json", dict(site=self.site))

    def next_palette(self, e=None):
        names = list(ui.PALETTES)
        self.palette = names[(names.index(self.palette) + 1) % len(names)]
        ui.use_palette(self.palette)
        self.remember()
        self.show()

    def side_bar(self):
        def tab(name, ic):
            on = name == self.tab
            return ft.Container(ft.Column([ui.icon(ic, 24, "on_tab" if on else "text"), T(name, 12, 7 if on else 4, "on_tab" if on else "text")], spacing=4,
                                          alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER), width=68, height=58, border_radius=6,
                                bgcolor=C["tab"] if on else None, border=ft.Border.all(1, C["tab_line"] if on else ft.Colors.TRANSPARENT), ink=True, on_click=lambda e: self.show(name))
        logo = ft.Container(ui.icon("wind", 24, "on_main"), width=40, height=40, border_radius=8, bgcolor=C["main"], alignment=ft.Alignment.CENTER)
        state = ft.Row([T("API", 12), ui.dot("ok" if server.on else "bad")], spacing=6, tight=True)
        return ft.Container(ft.Column([logo, gap(h=8)] + [tab(*t) for t in TABS] + [gap(), state, ui.icon_btn("palette-day-night-iec", f"Colours: {self.palette}", self.next_palette)],
                                      spacing=8, horizontal_alignment=ft.CrossAxisAlignment.CENTER), width=92, padding=ft.Padding.only(top=14, bottom=8), bgcolor=C["panel"],
                            border=ft.Border.only(right=ft.BorderSide(1, C["divider"])))

    def screen(self, title, actions, body):
        head = ft.Row([T(title, 18, 7, no_wrap=True, overflow=ft.TextOverflow.ELLIPSIS, expand=True)] + actions, spacing=10, height=40)
        return ft.Column([head] + body, spacing=12, expand=True, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def columns(self, *c):
        return ft.Row(list(c), spacing=12, expand=True, vertical_alignment=ft.CrossAxisAlignment.STRETCH)

    def no_site(self, title):
        back = [btn(f"Put site {x} back", lambda e, x=x: self.put_back(x)) for x in m.deleted_sites()]
        return self.screen(title, [], [panel("No site yet", [T("Add a site first, on the Input tab."), ft.Row([btn("Add a site", lambda e: self.show("Input"), "main")] + back, wrap=True)])])

    def pick_site(self, label):
        self.site = label
        self.sc, self.cmp, self.cmp_stats, self.res_data = None, None, {}, None
        self.res = dict(view=self.res["view"], tag=None, k=1.0, year=0, day=None)
        self.remember()

    def load_sites(self, only=None):
        def work():
            for label in [only] if only else m.site_labels():
                try:
                    self.info[label] = m.site_info(label)
                    self.info[label]["storms"] = m.storms(label) if self.info[label]["files"]["storm_list"] else []
                    self.info_error.pop(label, None)
                except Exception as e:                                  # one broken site must not hide the others
                    self.info_error[label] = str(e)
                if self.tab in ("Sites", "Scenario"):
                    self.show()
        self.background(work)

    def follow(self, info, done):
        """Watch a job and draw the screen again while it runs. done(result) when it worked."""
        self.job = info
        self.show()

        def work():
            while True:
                time.sleep(0.5)
                info = m.jobs.get(self.job["job"]).info()
                self.job = info
                if info["status"] not in ("waiting", "running"):
                    break
                if self.tab == ("Input" if info["kind"] == "add site" else "Scenario"):
                    self.show_job()
            self.job = None
            if info["status"] == "done":
                done(info["result"])
            else:
                self.show()
                self.say("Stopped" if info["status"] == "cancelled" else info["error"], bad=info["status"] != "cancelled")
        self.background(work)

    def job_box(self):
        self.job_text = T(self.job["step"], 14, 6)
        self.job_time = T(f"{self.job['seconds']:.0f} s", 13, c="soft")
        return [ft.Row([self.job_text, gap(), self.job_time]), ft.ProgressBar(color=C["sel"], bgcolor=C["section"], height=6, border_radius=3),
                btn("Stop", lambda e: self.safe(m.jobs.cancel, self.job["job"]))]

    def show_job(self):
        try:
            self.job_text.value, self.job_time.value = self.job["step"], f"{self.job['seconds']:.0f} s"
            self.job_text.update()
            self.job_time.update()
        except (AttributeError, RuntimeError):                          # the screen changed in between
            pass

    # -------------------------------------------------------------------------------------------- Input
    @staticmethod
    def empty_site():
        return dict(wind_file="", wave_file="", tracks_file="", buoy_files=[], label="", description="", lat="", lon="", build="2000-2017", validate="2018-2021", test="2022-2025")

    def tab_input(self):
        n, busy = self.new, bool(self.job and self.job["kind"] == "add site")

        def row(title, kind, note, key, name, page_link=None, link_text=None, many=False, types=("nc",)):
            done = bool(name)
            link = [] if done or not link_text else [ft.Container(T(link_text, 12, 6, "sel" if self.palette == "Day" else "on_tab"), on_click=lambda e: self.open_page(page_link), ink=True)]
            box = ft.Container(ft.Row([T(name or "No file chosen", 14, 6 if done else 4, "text" if done else "soft", expand=True, no_wrap=True, overflow=ft.TextOverflow.ELLIPSIS)] + ([ok()] if done else [])),
                               height=40, expand=True, padding=ft.Padding.symmetric(horizontal=10), border=ft.Border.all(1, C["line"]), border_radius=6, bgcolor=C["field"] if done else None)

            async def choose(e):
                await self.choose_file(key, title, types, many)
            fixed = key == "tracks_file" and m.TRACKS.exists()
            return ft.Column([ft.Row([T(title, 14, 7), T(kind, 12, c="soft"), gap()] + link, spacing=8, height=20),
                              ft.Row([box] + ([] if fixed else [btn("Change" if done else "Choose", choose, width=92, disabled=busy)]), spacing=8),
                              T(note, 12, c="soft")], spacing=3, tight=True)
        short = lambda p: Path(p).name if p else ""                      # noqa: E731
        tracks = m.TRACKS.name if m.TRACKS.exists() else short(n["tracks_file"])
        buoys = f"{len(n['buoy_files'])} files" if len(n["buoy_files"]) > 1 else short(n["buoy_files"][0]) if n["buoy_files"] else ""
        files = panel("Data files", [
            row("Wind and gust", "ERA5 file (.nc)", "Hourly u10, v10 and fg10", "wind_file", short(n["wind_file"]), ERA5_PAGE, "Get from Copernicus"),
            row("Waves", "ERA5 file (.nc)", "Hourly swh, for the same point and years", "wave_file", short(n["wave_file"]), ERA5_PAGE, "Get from Copernicus"),
            row("Typhoon tracks", "IBTrACS file (.csv)", "Already added. Every site uses it" if m.TRACKS.exists() else "West Pacific. Add it once and every site uses it", "tracks_file", tracks,
                IBTRACS_PAGE, "Get from NOAA", types=("csv",)),
            row("Buoy data", "Optional", "Only for checking the model against real readings", "buoy_files", buoys, many=True, types=("csv",)),
        ], expand=True, spacing=14, scroll=True)

        def put(key, recheck=False):
            def change(v):
                n[key] = v.strip()
                if recheck:
                    self.check_files()
                self.show_check()
            return change
        site = panel("Site", [
            ft.Row([field("Label", n["label"], put("label"), width=70), field("Description", n["description"], put("description"), expand=True)], spacing=10),
            ft.Row([field("Latitude", n["lat"], put("lat", True), expand=True), field("Longitude", n["lon"], put("lon", True), expand=True)], spacing=10),
            T("Use steps of 0.5 degrees, at sea.", 12, c="soft"),
            ft.Row([field("Build", n["build"], put("build"), expand=True), field("Validate", n["validate"], put("validate"), expand=True), field("Test", n["test"], put("test"), expand=True)], spacing=8),
        ], spacing=8)
        self.check_box = ft.Container(expand=True)
        self.add_btn = ft.Container()
        self.fill_check()
        return self.screen("Add a site", [btn("Clear", self.clear_new, disabled=busy), self.add_btn],
                           [self.columns(files, ft.Column([site, self.check_box], width=400, spacing=12, horizontal_alignment=ft.CrossAxisAlignment.STRETCH))])

    def fill_check(self):
        n, c = self.new, self.check
        have = sum(bool(n[k]) for k in ("wind_file", "wave_file")) + bool(n["tracks_file"] or m.TRACKS.exists())
        ready = isinstance(c, dict) and bool(c.get("ready"))
        if self.job and self.job["kind"] == "add site":
            self.check_box.content = panel(f"Adding {self.job['site']}", self.job_box(), expand=True)
        else:
            wait = T("Checking" if c == "busy" else "Not checked", 13, c="soft")
            good = lambda s: ft.Row([T(s, 13, 6), ok()], spacing=6, tight=True)      # noqa: E731
            rows = [pair("Files added", good("3 of 3") if have == 3 else T(f"{have} of 3", 13, c="soft"), True, False)]
            if isinstance(c, dict) and "error" not in c:
                hours = f"{c['hours_found']:,} of {c['hours_needed']:,}"
                rows += [pair("Hours found", good(hours) if ready else T(hours, 13, 6, "bad"), soft=False), pair("Point is in both ERA5 files", good("Yes"), soft=False)]
            else:
                rows += [pair("Hours found", wait, soft=False), pair("Point is in both ERA5 files", T(wait.value, 13, c="soft"), soft=False)]
            msg = c.get("error") or c.get("message") if isinstance(c, dict) else None
            if msg:
                rows.append(ft.Container(T(msg, 13, 6, "bad"), padding=ft.Padding.only(top=8)))
            state = ok("Ready") if ready else T("Checking" if c == "busy" else "Problem" if msg else "Files needed" if have < 3 else "Point needed", 12, 6, "bad" if msg else "soft")
            self.check_box.content = panel("Check", rows, [state], expand=True, spacing=0, pad=ft.Padding.only(left=12, right=12, top=4, bottom=8), scroll=True)
        self.add_btn.content = btn("Add site", self.add_site, "main", disabled=not (ready and n["label"]) or bool(self.job))

    def show_check(self):
        self.fill_check()
        self.check_box.update()
        self.add_btn.update()

    def clear_new(self, e=None):
        self.new, self.check = self.empty_site(), None
        self.checking += 1
        self.show()

    async def open_page(self, url):
        await ft.UrlLauncher().launch_url(url)

    async def choose_file(self, key, title, types, many):
        got = await ft.FilePicker().pick_files(dialog_title=title, file_type=ft.FilePickerFileType.CUSTOM, allowed_extensions=list(types), allow_multiple=many)
        paths = [f.path for f in got or [] if f.path]
        if paths:
            self.file_chosen(key, paths, many)

    def file_chosen(self, key, paths, many=False):
        if many:
            if self.safe(m.check_buoys, paths) is None:
                return
            self.new[key] = paths
        else:
            self.new[key] = paths[0]
        self.check_files()
        self.show()

    def check_files(self):
        """Look into the files as soon as everything needed is there."""
        n = self.new
        self.checking += 1
        turn, self.check = self.checking, None
        try:
            lat, lon = float(n["lat"]), float(n["lon"])
        except ValueError:
            return
        if not (n["wind_file"] and n["wave_file"] and (n["tracks_file"] or m.TRACKS.exists())):
            return
        self.check = "busy"

        def work():
            time.sleep(0.4)                                             # the person may still be typing
            if turn != self.checking:
                return
            try:
                r = m.check_inputs(n["wind_file"], n["wave_file"], lat, lon, None if m.TRACKS.exists() else n["tracks_file"])
            except m.ModelError as e:
                r = dict(error=str(e))
            if turn == self.checking:
                self.check = r
                if self.tab == "Input":
                    self.show_check()
        self.background(work)

    def add_site(self, e=None):
        n = self.new
        info = self.safe(lambda: m.add_site(n["label"], n["description"], float(n["lat"]), float(n["lon"]), n["wind_file"], n["wave_file"],
                                            None if m.TRACKS.exists() else n["tracks_file"], n["build"], n["validate"], n["test"], n["buoy_files"]))
        if info:
            def done(result):
                self.new, self.check = self.empty_site(), None
                self.pick_site(result["site"])
                self.show("Sites")
                self.load_sites(result["site"])
                self.say(f"Site {result['site']} is ready")
            self.follow(info, done)

    # -------------------------------------------------------------------------------------------- Sites
    def tab_sites(self):
        labels = m.site_labels()
        if not labels:
            return self.no_site("Sites")
        if self.site not in labels:
            self.site = labels[0]

        def card(s):
            on, i = s == self.site, self.info.get(s)
            right = f"{i['storms_per_year']:.2f} storms / year" if i and "storms_per_year" in i else "Loading" if s not in self.info_error and not i else "Not ready"
            bar = ui.shares(i["real_weather"]["level_share_pct"], 12) if i and "real_weather" in i else ft.Container(height=12, bgcolor=C["section"])

            def pick(e):
                self.pick_site(s)
                self.show()
            return ft.Container(ft.Column([ft.Row([T(f"Site {s}", 15, 7), gap(), T(right, 12, c="soft")]), bar], spacing=8, alignment=ft.MainAxisAlignment.CENTER), height=84,
                                padding=ft.Padding.symmetric(horizontal=12), border=ft.Border.all(2 if on else 1, C["sel" if on else "line"]), border_radius=8, bgcolor=C["bg" if on else "field"], ink=True, on_click=pick)
        gone = m.deleted_sites()
        back = [ft.PopupMenuButton(ft.Container(T("Put a deleted site back", 13, 6, "soft"), padding=8), tooltip="", bgcolor=C["panel"],
                                   items=[ft.PopupMenuItem(T(f"Site {x}", 14), on_click=lambda e, x=x: self.put_back(x), height=40) for x in gone])] if gone else []
        cards = ft.Column([card(s) for s in labels] + back, width=226, spacing=8, scroll=ft.ScrollMode.AUTO)
        i, err = self.info.get(self.site), self.info_error.get(self.site)
        use = btn("Use this site", lambda e: self.show("Scenario"), "main", disabled=not (i and i["ready"]))
        top = [btn("Delete site", self.delete_site, "flat"), btn("Add site", lambda e: self.show("Input")), use]
        title = f"Site {self.site}"
        if not i or "real_weather" not in i:
            text = err or ("This site has no hourly series yet." if i else "Working out the numbers. The first time takes a little while.")
            return self.screen(title, top, [self.columns(cards, panel("Real weather", [T(text)] + ([] if err or i else [ft.ProgressBar(color=C["sel"], bgcolor=C["section"])]), expand=True))])
        r, y = i["real_weather"], i["years"]["build"]

        def number(name, v, unit):
            return ft.Column([T(name, 12, c="soft"), ft.Row([T(v, 24, 7), T(unit, 14, 6)], spacing=5, vertical_alignment=ft.CrossAxisAlignment.END)], spacing=0, expand=True)
        w, sh = r["worst_year"], r["level_share_pct"]
        real = panel(f"Real weather, {y[0]} to {y[1]}", [
            ft.Row([number("Strongest wind", f"{w['wind_kt']:.1f}", "kt"), number("Strongest gust", f"{w['gust_kt']:.1f}", "kt"), number("Highest waves", f"{w['hs_m']:.2f}", "m"),
                    number("Storms", f"{i.get('storms_per_year', 0):.2f}", "/ year")], spacing=12),
            ui.shares(sh, 24),
            ft.Row([T(f"{n} {v:.1f} %", 12) for n, v in zip(LEVELS, sh)] + [gap(), ok("Data files ready") if i["ready"] else T("A data file is missing", 12, 6, "bad")], spacing=16)])
        st = i["storms"]
        w_ = 100
        rows = [line_row([head_cell_left("Storm"), ui.head_cell("Closest", w_), ui.head_cell("Wind (kt)", w_), ui.head_cell("Gust (kt)", w_), ui.head_cell("Waves (m)", w_)], 30, True)]
        lines = [line_row([T(s["storm"], 13, 6, expand=True), ui.num_cell(f"{s['km']:.0f} km", w_), ui.num_cell(f"{s['wind_kt']:.1f}", w_), ui.num_cell(f"{s['gust_kt']:.1f}", w_),
                           ui.num_cell(f"{s['hs_m']:.2f}", w_)], 38) for s in ([x for x in st if x["in_build_years"]][:6] if not self.all_storms else st)]

        def toggle(e):
            self.all_storms = not self.all_storms
            self.show()
        table = panel("All storms, 2000 to 2025" if self.all_storms else "Strongest storms", rows + [ft.Column(lines, spacing=0, expand=True, scroll=ft.ScrollMode.AUTO)],
                      [btn("Show less" if self.all_storms else "Show all", toggle, "flat")], expand=True, spacing=0, pad=ft.Padding.only(left=12, right=12, top=4, bottom=8))
        return self.screen(title, top, [self.columns(cards, ft.Column([real, table], spacing=12, expand=True, horizontal_alignment=ft.CrossAxisAlignment.STRETCH))])

    def delete_site(self, e=None):
        label = self.site
        mb = m.site_files_mb(label)
        choice = dict(files=False)
        text = T("", 13, c="soft")

        def tell():
            text.value = ("Its files are deleted for good. This cannot be undone." if choice["files"] else "Its files stay in the weather folder, and you can put the site back later.")

        def change(on):
            choice["files"] = on
            tell()
            text.update()
        tell()
        size = f"{mb / 1000:.1f} GB" if mb and mb >= 1000 else f"{mb} MB"
        body = [T(f"Site {label} is taken off the list, with its scenarios.", 14)]
        if mb is not None:
            body.append(ft.Row([ui.tick(False, change), T(f"Also delete its files ({size})", 14)], spacing=10))

        def yes(e):
            self.close_dialog()
            done = self.safe(lambda: m.delete_site(label, choice["files"]) or True)
            if done:
                self.info.pop(label, None)
                left = m.site_labels()
                self.pick_site(left[0] if left else None)
                self.piece.update(site=None, tag=None)
                self.piece_data = None
                self.show()
                self.say(f"Site {label} is deleted")
        self.ask(f"Delete site {label}?", body + [text], "Delete", yes)

    def put_back(self, label):
        if self.safe(lambda: m.restore_site(label) or True):
            self.pick_site(label)
            self.show()
            self.load_sites(label)
            self.say(f"Site {label} is back")

    # -------------------------------------------------------------------------------------------- Scenario
    def default_scenario(self):
        return api.ScenarioIn().model_dump(mode="json")

    def tab_scenario(self):
        if self.site is None:
            return self.no_site("Scenario")
        i = self.info.get(self.site)
        if not i or not i.get("storms"):
            return self.screen(f"Scenario | Site {self.site}", [], [panel("Settings", [T("Loading the site." if not i else "This site has no storm list yet.")])])
        if self.sc is None:
            self.sc = {**self.default_scenario(), **(m.draft(self.site) or {})}
        s, real = self.sc, i["storms_per_year"]
        busy = bool(self.job)

        def put(key, kind=str, redraw=False):
            def change(v):
                try:
                    s[key] = kind(v)
                except ValueError:
                    return
                self.show() if redraw else self.words()
            return change
        self.word_box = T("", 13)
        self.words(False)
        knobs = []
        if s["storms"] == "observed":
            knobs.append(ui.slider("Storms per year", s["rate_scale"] * real, 0, round(real * 3, 1), 0.05, lambda v: f"{v:.2f}", lambda v: put("rate_scale", float)(v / real if real else 1)))
        elif s["storms"] in ("fixed", "named"):
            knobs.append(ui.slider("Storms every year", s["storms_per_year"], 1, 10, 1, lambda v: f"{v:.0f}", put("storms_per_year", lambda v: int(round(v)))))
        if s["storms"] != "none":
            knobs.append(ui.slider("Strength", s["strength"], 0.5, 1.5, 0.05, lambda v: f"× {v:.2f}".rstrip("0").rstrip(".") if v != 1 else "× 1.0", put("strength", lambda v: round(v, 2))))
            knobs.append(ui.slider("Move north (km)", s["move_north_km"], -150, 150, 5, lambda v: f"{v:.0f}", put("move_north_km", round)))

        def toggle(e):
            self.more = not self.more
            self.show()
        more = ft.Container(ft.Row([T("More settings", 14, 6, expand=True), T("Background, track, dates, waves", 12, c="soft"), ft.Icon(ft.Icons.EXPAND_LESS if self.more else ft.Icons.CHEVRON_RIGHT, size=20, color=C["text"])]),
                            height=44, padding=ft.Padding.symmetric(horizontal=12), border=ft.Border.all(1, C["line"]), border_radius=6, bgcolor=C["field"], ink=True, on_click=toggle)
        extra = []
        if self.more:
            bgs = [("masked", "Calm weeks only"), ("asis", "Every week")]
            extra = [select("Background weather", bgs, put("background", str, True), dict(bgs)[s["background"]])]
            if s["storms"] != "none":
                extra += [ui.slider("Move east (km)", s["move_east_km"], -150, 150, 5, lambda v: f"{v:.0f}", put("move_east_km", round)),
                          ui.slider("Random move (km)", s["random_move_km"], 0, 150, 5, lambda v: f"{v:.0f}", put("random_move_km", round)),
                          ui.slider("Shift dates (± days)", s["date_shift_days"], 0, 30, 1, lambda v: f"{v:.0f}", put("date_shift_days", lambda v: int(round(v)))),
                          ui.slider("Storm size", s["radius_scale"], 0.5, 2, 0.05, lambda v: f"× {v:.2f}", put("radius_scale", lambda v: round(v, 2))),
                          ui.slider("Wave growth", s["wave_growth"], 0.5, 2.5, 0.1, lambda v: f"{v:.1f}", put("wave_growth", lambda v: round(v, 1)))]

        def reset(e):
            self.sc = self.default_scenario()
            self.show()

        def save(e):
            m.draft(self.site, s)
            self.say("Settings saved")
        whole = lambda v: int(v)                                         # noqa: E731
        settings = panel("Settings", [ft.Row([field("Years", s["years"], put("years", whole), expand=True), field("Seed", s["seed"], put("seed", whole), expand=True)], spacing=12),
                                      ft.Column([T("Storms", 14, 7), seg(MODES, s["storms"], put("storms", str, True))], spacing=8, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                                      ft.Column(knobs, spacing=2)] + [more] + ([ft.Column(extra, spacing=4, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)] if extra else []) +
                         [ft.Container(self.word_box, padding=12, border_radius=6, bgcolor=C["section"])], [btn("Reset", reset, "flat")], expand=True, scroll=True, spacing=14)
        named = s["storms"] == "named"
        pool = [x for x in i["storms"] if x["usable"] and (named or x["in_build_years"])]

        def mark(name):
            def change(on):
                s["named"] = [x for x in s["named"] if x != name] + ([name] if on else [])
                self.words()
                self.count.value = f"{len(s['named'])} of {len(pool)}"
                self.count.update()
            return change
        self.count = T(f"{len(s['named'])} of {len(pool)}" if named else "0" if s["storms"] == "none" else len(pool), 13, c="soft")
        lines = [] if s["storms"] == "none" else [line_row(([ui.tick(x["storm"] in s["named"], mark(x["storm"]))] if named else []) + [T(x["storm"], 13, 6, expand=True), ui.num_cell(f"{x['wind_kt']:.1f}", 60)], 37) for x in pool]
        storms = panel("Pick storms" if named else "Storms to draw from", [line_row([head_cell_left("Storm"), ui.head_cell("Wind (kt)", 60)], 30, True), ft.Column(lines, spacing=0, expand=True, scroll=ft.ScrollMode.AUTO)],
                       [self.count], expand=True, spacing=0, pad=ft.Padding.only(left=12, right=12, top=4, bottom=8))
        if self.job and self.job["kind"] in ("scenario", "preview"):
            run = panel("Running", self.job_box())
        else:
            self.run_btn = btn(f"Run {s['years']} years", lambda e: self.run(False), "main", "media-play", disabled=busy)
            run = panel("Run", [btn(f"Preview {m.PREVIEW_YEARS} years", lambda e: self.run(True), disabled=busy), self.run_btn], spacing=8)
        name = entry(s["name"], put("name"), width=220)
        return self.screen(f"Scenario | Site {self.site}", [name, btn("Save", save)],
                           [self.columns(settings, ft.Column([storms, run], width=304, spacing=12, horizontal_alignment=ft.CrossAxisAlignment.STRETCH))])

    def words(self, draw=True):
        """The scenario in plain words, kept up to date while the person changes things."""
        s, real = self.sc, self.info[self.site]["storms_per_year"]
        a = f"{s['years']} made-up years that follow the real seasons"
        if s["storms"] == "none":
            a += ", without any typhoons."
        else:
            many = lambda n: f"{n} storm" + ("" if n == 1 else "s")      # noqa: E731
            a += {"observed": f", with about {s['rate_scale'] * real:.2f} real storms each",
                  "fixed": f", with exactly {many(s['storms_per_year'])} each",
                  "named": f", with {many(s['storms_per_year'])} each, drawn from " + (", ".join(s["named"][:3]) + (f" and {len(s['named']) - 3} more" if len(s["named"]) > 3 else "") if s["named"] else "the storms you pick")}[s["storms"]]
            change = []
            if s["strength"] != 1:
                change.append(f"{abs(s['strength'] - 1) * 100:.0f} % {'stronger' if s['strength'] > 1 else 'weaker'}")
            ns, ew = s["move_north_km"], s["move_east_km"]
            move = [f"{abs(ns):.0f} km {'north' if ns > 0 else 'south'}"] * bool(ns) + [f"{abs(ew):.0f} km {'east' if ew > 0 else 'west'}"] * bool(ew)
            if move:
                change.append("moved " + " and ".join(move))
            if s["random_move_km"]:
                change.append(f"moved at random by about {s['random_move_km']:.0f} km")
            if s["date_shift_days"]:
                change.append(f"up to {s['date_shift_days']} days earlier or later")
            if s["radius_scale"] != 1:
                change.append(f"{s['radius_scale']:g} times the size")
            a += (". The storms are " + ", ".join(change) + ".") if change else ", on their real dates, tracks and strength."
        self.word_box.value = a
        if draw:
            self.word_box.update()
            if not self.job and getattr(self, "run_btn", None):
                self.run_btn.content.controls[-1].value = f"Run {s['years']} years"
                self.run_btn.update()

    def run(self, preview):
        try:
            s = api.ScenarioIn(**self.sc).model_dump(mode="json")
        except ValueError as e:
            first = e.errors()[0]
            return self.say(f"{str(first['loc'][-1]).replace('_', ' ').capitalize()}: {first['msg'].lower()}", bad=True)
        info = self.safe(m.run_scenario, self.site, s, preview)
        if info:
            site = self.site

            def done(r):
                self.cmp = None
                if self.site == site:
                    self.res.update(tag=r["scenario"], k=r["strength"], year=0, day=None, view="Week")
                    self.res_data = None
                    if self.tab == "Scenario":
                        return self.show("Results")
                self.say(f"The scenario for site {site} is ready")
            self.follow(info, done)

    # -------------------------------------------------------------------------------------------- Results
    def choices(self, label, preview=True, real=True):
        """[((tag, strength), text)] of everything on disk for a site."""
        out = [((s["scenario"], k), s["name"] if s["preview"] else f"{s['name']} × {k:g}") for s in m.scenarios(label) if preview or not s["preview"] for k in s["strengths"]]
        return out + ([(("real", 1.0), "Real weather")] if real else [])

    def newest(self, label):
        """(tag, strength) of the scenario made last."""
        s = max((x for x in m.scenarios(label) if not x["preview"]), key=lambda x: x["made"], default=None)
        return s and (s["scenario"], s["strengths"][0])

    def tab_results(self):
        if self.site is None:
            return self.no_site("Results")
        r = self.res

        def view(v):
            r["view"] = v
            self.show()
        toggle = seg([("Week", "Week"), ("Compare", "Compare")], r["view"], view, 200)
        if r["view"] == "Compare":
            return self.compare_view(toggle)
        opts = self.choices(self.site)
        if (r["tag"], r["k"]) not in dict(opts):
            r["tag"], r["k"] = self.newest(self.site) or opts[0][0]
            r["year"], r["day"], self.res_data = 0, None, None

        def pick(key):
            r["tag"], r["k"] = key
            r["day"], self.res_data = None, None
            self.show()
        head = [select(None, opts, pick, dict(opts)[(r["tag"], r["k"])], width=240), toggle, btn("Send to twin", self.to_connect, "main")]
        d = self.res_data
        if d is None:
            self.load_results()
            return self.screen(f"Results | Site {self.site}", head, [panel("Loading", [ft.ProgressBar(color=C["sel"], bgcolor=C["section"])])])
        return self.screen(f"Results | Site {self.site}", head, [self.columns(ft.Column([self.year_panel(d), self.storm_panel(d)], width=326, spacing=12, horizontal_alignment=ft.CrossAxisAlignment.STRETCH), self.week_panel(d))])

    def load_results(self):
        self.res_turn += 1
        turn, r, site = self.res_turn, dict(self.res), self.site

        def work():
            s = m.Scenario(site, r["tag"], r["k"])
            year = min(max(r["year"], s.first), s.last)
            y = m.year_view(site, r["tag"], r["k"], year)
            day = r["day"]
            if day is None:                                             # open at the strongest storm of the year, or the roughest day
                worst = max(y["storms"], key=lambda x: x["peak_gust_kt"], default=None)
                at = worst["closest_hour"] // 24 if worst else y["daily_level"].index(max(y["daily_level"]))
                day = at - 3
            day = min(max(day, 0), 358)
            week = m.episode(site, r["tag"], r["k"], year, m.hour_label(day * 24), 168)
            if turn == self.res_turn:
                self.res.update(year=year, day=day)
                self.res_data = dict(year=y, week=week, day=day)
                if self.tab == "Results":
                    self.show()
        self.background(work)

    def go(self, year=None, day=None):
        if year is not None:
            y = self.res_data["year"]
            if not y["first_year"] <= year <= y["last_year"]:
                return
            self.res.update(year=year, day=None)
        if day is not None:
            self.res["day"] = min(max(day, 0), 358)
        self.load_results()

    def year_panel(self, d):
        y, day = d["year"], d["day"]

        def cell(w):
            return 34, (w - 34 + 2) / 31, 21.6                           # left edge, step across, step down

        def draw(w, h):
            x0, dx, dy = cell(w)
            out, k = [], 0
            for i, (name, n) in enumerate(MONTHS):
                out.append(ui.label(0, i * dy + 8, name, 12, 4, "soft"))
                for j in range(n):
                    lv = y["daily_level"][k]
                    out.append(ui.rect(x0 + j * dx, i * dy + 1, dx - 2, 14, f"l{lv}" if lv else "section", radius=2))
                    if day <= k < day + 7:
                        out.append(ui.frame(x0 + j * dx - 0.5, i * dy + 0.5, dx - 1, 15, "text", 1.8, 2))
                    k += 1
            return out

        def tap(x, yy, w, h):
            x0, dx, dy = cell(w)
            i, j = int(yy // dy), int((x - x0) // dx)
            if 0 <= i < 12 and 0 <= j < MONTHS[i][1]:
                self.go(day=sum(n for _, n in MONTHS[:i]) + j)

        def typed(v):
            if v.strip().isdigit() and int(v) != y["year"]:
                if y["first_year"] <= int(v) <= y["last_year"]:
                    self.go(year=int(v))
                else:
                    self.say(f"Pick a year from {y['first_year']} to {y['last_year']}", bad=True)
        jump = ft.Container(entry(y["year"], on_done=typed, width=64), height=32)
        return panel("Year", [drawing(draw, height=258, on_tap=tap)],
                     [jump, ui.icon_btn("chevron-left-google", "Earlier year", lambda e: self.go(year=y["year"] - 1)), ui.icon_btn("chevron-right-google", "Later year", lambda e: self.go(year=y["year"] + 1))])

    def storm_panel(self, d):
        a = d["day"] * 24
        here = [s for s in d["week"]["storms"] if a <= s["closest_hour"] < a + 168]
        every = d["year"]["storms"]
        menu = []
        if every:
            menu = [ft.PopupMenuButton(ft.Row([T(f"{len(every)} this year", 12, 6), ft.Icon(ft.Icons.ARROW_DROP_DOWN, size=18, color=C["text"])], spacing=0, tight=True), tooltip="", bgcolor=C["panel"],
                                       items=[ft.PopupMenuItem(T(f"{s['storm']}  |  {when(s['closest_hour'])}", 13), on_click=lambda e, h=s["closest_hour"]: self.go(day=h // 24 - 3), height=36) for s in every])]
        if not here:
            text = "No typhoon this week."
            return panel("Typhoon", [T(text, 13, c="soft")], menu, expand=True)
        s = max(here, key=lambda x: x["peak_gust_kt"])
        w = s["warnings"]["24"]
        rows = [pair("Warning, 24 h before", when(w["hour"]) if w["utc"] else "The year before", True), pair("Level 3 starts", when(s["level3_hour"]) if s["level3_hour"] is not None else "Not reached"),
                pair("Closest", when(s["closest_hour"])), pair("Strongest wind | gust", f"{s['peak_wind_kt']:.0f} | {s['peak_gust_kt']:.0f} kt")]
        if len(here) > 1:
            rows.append(pair("Also this week", ", ".join(x["storm"] for x in here if x is not s)))
        return panel(s["storm"], rows, menu, expand=True, icon_name="alerts-caution-twotone", spacing=0, pad=ft.Padding.only(left=12, right=12, top=4, bottom=4), scroll=True)

    def week_panel(self, d):
        rows, day = d["week"]["weather"], d["day"]
        a = day * 24
        storms = [s for s in d["week"]["storms"]]
        runs = lambda f: [(i, j, v) for i, j, v in _runs([f(r) for r in rows])]                 # noqa: E731

        def draw(w, h):
            x0 = 44
            px = (w - x0) / len(rows)
            out = []
            for k in range(7):
                x = x0 + k * 24 * px
                out += [ui.rect(x, 0, 1, 20, "line"), ui.label(x + 6, 10, day_text(day + k), 13, 6)]
            bands = runs(lambda r: r["level"])
            for i, j, lv in bands:
                x, ww = x0 + i * px, (j - i) * px
                out.append(ui.rect(x, 28, ww, 26, f"l{lv}" if lv else "section"))
                s = LEVELS[lv] if ww > 7.4 * len(LEVELS[lv]) + 8 else f"Level {lv}" if ww > 50 else str(lv) if ww > 11 else ""
                if s:
                    out.append(ui.label(x + ww / 2, 41, s, 12, 6, f"o{lv}" if lv else "soft", "center"))
            for i, j, name in runs(lambda r: r["storm"]):
                if name:
                    x, ww = x0 + i * px, (j - i) * px
                    out.append(ui.frame(x + 1, 63, ww - 2, 22, "text"))
                    if ww > len(name) * 7.5:
                        out.append(ui.label(x + ww / 2, 74, name, 12, 7, "text", "center"))
            top, foot = 122, 6
            room = h - top - foot - 34
            h1, h2 = room * 0.6, room * 0.4
            out += [ui.label(0, 105, "Wind and gust (kt)", 13, 6), ui.rect(w - 138, 104, 26, 2, "text"), ui.label(w - 106, 105, "Wind", 12), ui.label(w - 28, 105, "Gust", 12)]
            out.append(ui.polyline([(w - 60, 105), (w - 34, 105)], "gust", 2, [6, 4]))
            y2 = top + h1 + 34
            out.append(ui.label(0, y2 - 17, "Wave height (m)", 13, 6))

            def chart(y, hh, keys, least, steps):
                peak = max(max(r[k] for r in rows) for k, _, _ in keys)
                step = next(s for s in steps if max(least, peak) / s <= 4.2)
                n = max(1, int(-(-max(least, peak) // step)))
                size = n * step
                Y = lambda v: y + hh - v / size * hh                     # noqa: E731
                for i, j, lv in bands:
                    if lv:
                        out.append(ui.rect(x0 + i * px, y, (j - i) * px, hh, f"l{lv}", 0.28))
                for t in range(1, n + 1):
                    out.extend([ui.rect(x0, Y(t * step), w - x0, 1, "line"), ui.label(x0 - 8, Y(t * step), f"{t * step:g}", 12, 4, "soft", "right")])
                for k, c, dash in keys:
                    out.append(ui.polyline([(x0 + (i + 0.5) * px, Y(r[k])) for i, r in enumerate(rows)], c, 2, dash))
                for s in storms:
                    if a <= s["closest_hour"] < a + 168:
                        x = x0 + (s["closest_hour"] - a) * px
                        out.append(ui.polyline([(x, y), (x, y + hh)], "text", 1.5, [3, 3]))
            chart(top, h1, [("gust_kt", "gust", [6, 4]), ("wind_kt", "text", None)], 60, (20, 25, 50))
            chart(y2, h2, [("hs_m", "text", None)], 3, (1, 2, 4, 5))
            return out
        real = d["year"]["scenario"] == "real"
        return panel(f"Week of {day_text(day, True)}" + (f" {d['year']['year']}" if real else ""), [drawing(draw, expand=True)],
                     [T("UTC", 12, c="soft"), ui.icon_btn("chevron-left-google", "Earlier week", lambda e: self.go(day=day - 7)), ui.icon_btn("chevron-right-google", "Later week", lambda e: self.go(day=day + 7))], expand=True)

    # --- compare
    def compare_view(self, toggle):
        site = self.site
        opts = self.choices(site, preview=False, real=False)
        if self.cmp is None:
            mine = [k for k, _ in opts if k[0] == self.res["tag"]] or [k for k, _ in opts if k[0] == self.newest(site)[0]] if opts else []
            self.cmp = mine[:3]
        self.load_compare()
        stats = self.cmp_stats
        head = [toggle, btn("Save table", self.save_table, disabled=not stats.get("real"))]
        W = 84

        def mark(key):
            def change(on):
                if on and len(self.cmp) >= 4:
                    self.say("Compare up to 4 scenarios at a time", bad=True)
                else:
                    self.cmp = [k for k, _ in opts if k in self.cmp and k != key or (on and k == key)]
                self.show()
            return change

        def line(name, key, box):
            s = stats.get(key)
            on = key == "real" or key in self.cmp
            if s and on:
                t = s["typical_year"]
                cells = [ft.Container(ui.shares(s["level_share_pct"], 16), expand=True)] + [ui.num_cell(v, W) for v in (f"{s['level_share_pct'][3]:.2f}", f"{t['wind_kt']:.1f}", f"{t['gust_kt']:.1f}", f"{t['hs_m']:.2f}")]
            else:
                cells = [T("Working it out" if on else "", 12, c="soft", expand=True)]
            return line_row([ft.Container(box, width=24), T(name, 13, 6, width=200, no_wrap=True, overflow=ft.TextOverflow.ELLIPSIS)] + cells, 42)
        y = self.info.get(site, {}).get("years", {}).get("build", [2000, 2017])
        top = line_row([ft.Container(width=24), T("Scenario", 12, 6, "soft", width=200), head_cell_left("Share of hours")] + [ui.head_cell(x, W) for x in ("Level 3 (%)", "Wind (kt)", "Gust (kt)", "Waves (m)")], 30, True)
        lines = [line(f"Real, {y[0]} to {y[1]}", "real", None)] + [line(t, k, ui.tick(k in self.cmp, mark(k))) for k, t in opts]
        table = panel("Typical year", [top, ft.Column(lines, spacing=0, scroll=ft.ScrollMode.AUTO, height=min(5, len(lines)) * 42 + 2)] + ([] if opts else [T("Run a scenario to compare it with the real weather.", 13, c="soft")]),
                      spacing=0, pad=ft.Padding.only(left=12, right=12, top=4, bottom=8))
        shown = [("Real", "real")] + [(t, k) for k, t in opts if k in self.cmp]

        def bars(title, key, unit, digits):
            vals = [(n, stats[k]["worst_year"][key], k == "real") for n, k in shown if k in stats]
            big = max([v for _, v, _ in vals], default=1) * 1.1

            def bar(v, c):
                return drawing(lambda w, h: [ui.rect(0, 0, w, h, "section", radius=4), ui.rect(0, 0, w * v / big, h, c, radius=4)], height=18, expand=True)
            same = len({k[0] for _, k in shown[1:]}) <= 1

            def short(n):                                                # the strength always stays readable
                name, _, k = n.rpartition(" × ")
                return f"× {k}" if same else n if len(n) <= 13 else f"{name[:6].strip()}… × {k}"
            return panel(title, [ft.Row([T(n if r else short(n), 13, width=44 if same else 104, no_wrap=True, overflow=ft.TextOverflow.ELLIPSIS), bar(v, "real" if r else "sel"),
                                         T(f"{v:.{digits}f} {unit}", 14, 7, width=70, text_align=ft.TextAlign.RIGHT)], spacing=8, height=20) for n, v, r in vals],
                         [T("Worst year", 12, c="soft")], expand=True, spacing=8)
        note = ""
        real = stats.get("real")
        if real:
            over = [t for k, t in opts if k in self.cmp and k in stats and (stats[k]["worst_year"]["gust_kt"] > real["worst_year"]["gust_kt"] + 0.05 or stats[k]["worst_year"]["hs_m"] > real["worst_year"]["hs_m"] + 0.005)]
            note = f"{', '.join(over)}: goes past the real weather of these years, so treat it as a stress test." if over else ""
        return self.screen(f"Compare scenarios | Site {site}", head, [table, ft.Row([bars("Wind", "wind_kt", "kt", 1), bars("Gust", "gust_kt", "kt", 1), bars("Waves", "hs_m", "m", 2)], spacing=12, height=210, vertical_alignment=ft.CrossAxisAlignment.STRETCH),
                                                                                 T(note, 13, c="soft")])

    def load_compare(self):
        need = [k for k in ["real"] + self.cmp if k not in self.cmp_stats]
        if not need or self.cmp_busy:
            return
        self.cmp_busy, site = True, self.site

        def work():
            try:
                for k in need:
                    rows = m.compare(site, [] if k == "real" else [k])
                    if site != self.site:
                        return
                    self.cmp_stats["real"] = rows[0]
                    if k != "real":
                        self.cmp_stats[k] = rows[1]
            finally:
                self.cmp_busy = False
                if self.tab == "Results" and self.res["view"] == "Compare":
                    self.show()
        self.background(work)

    def save_table(self, e=None):
        rows = [self.cmp_stats[k] for k in ["real"] + self.cmp if k in self.cmp_stats]
        f = self.safe(m.save_table, self.site, rows)
        if f:
            self.say(f"Saved in weather/{f}")

    # -------------------------------------------------------------------------------------------- Connect
    def to_connect(self, e=None):
        d = self.res_data
        self.piece.update(site=self.site, tag=self.res["tag"], k=self.res["k"])
        if d:
            self.piece.update(year=str(d["year"]["year"]), start=day_text(d["day"]), hours=168)
        self.piece_data = None
        self.show("Connect")

    def tab_connect(self):
        twins = m.twins()
        if self.twin not in [t["twin"] for t in twins]:
            self.twin = twins[0]["twin"] if twins else None

        def pick(tid):
            self.twin, self.piece_data = tid, None
            self.show()

        def card(t):
            on = t["twin"] == self.twin
            state = "Connected" if t["connected"] else "Weather is waiting" if t["last_sent"] and (t["last_picked_up"] or 0) < t["last_sent"] else "Not connected"
            return ft.Container(ft.Row([ft.Column([T(t["name"], 15, 6, no_wrap=True, overflow=ft.TextOverflow.ELLIPSIS), T(state, 13, c="soft")], spacing=0, expand=True, alignment=ft.MainAxisAlignment.CENTER), ui.dot("ok" if t["connected"] else "line", 10)]),
                                height=62, padding=ft.Padding.symmetric(horizontal=14), border=ft.Border.all(2 if on else 1, C["sel" if on else "line"]), border_radius=8, bgcolor=C["bg" if on else "field"], ink=True, on_click=lambda e: pick(t["twin"]))
        left = ft.Column([card(t) for t in twins] + [btn("Add twin", self.add_twin)], width=200, spacing=8, scroll=ft.ScrollMode.AUTO, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        t = next((t for t in twins if t["twin"] == self.twin), None)
        mid = self.twin_panel(t) if t else panel("No twin yet", [T("Add a twin to send weather to it.")], expand=True)

        async def copy(e):
            await ft.Clipboard().set(f"http://localhost:{PORT}")
            self.say("Copied")

        def switch(e):
            if server.on:
                server.stop()
                time.sleep(0.3)
            else:
                server.start()
                if server.problem:
                    self.say(server.problem, bad=True)
            self.show()
        bar = ft.Container(ft.Row([ui.dot("ok" if server.on else "bad"), T("API for any twin", 13, 6), T(f"http://localhost:{PORT}" if server.on else server.problem or "Stopped", 13, selectable=True), gap(), btn("Copy", copy, "flat"), btn("Stop" if server.on else "Start", switch, "flat")], spacing=10),
                           height=48, padding=ft.Padding.only(left=14, right=4), border=ft.Border.all(1, C["outline"]), border_radius=8, bgcolor=C["panel"])
        return self.screen("Connect a twin", [], [self.columns(left, mid, self.send_panel(t)), bar])

    def save_twin(self, t, **change):
        keep = {k: t[k] for k in ("name", "step_minutes", "utc_offset")}
        raw = m.get_twin(t["twin"]).get("limits")
        got = self.safe(lambda: m.save_twin(**{**keep, "limits": raw, **change}, tid=t["twin"]))
        self.piece_data = None
        self.show()
        return got

    def twin_panel(self, t):
        def limit(key, i):
            def done(v):
                v = v.strip().lower()
                try:
                    x = None if v in ("off", "") else float(v)
                except ValueError:
                    self.show()
                    return self.say("Type a number, or Off", bad=True)
                if x == t["limits"][key][i]:
                    return
                new = {k: list(a) for k, a in t["limits"].items()}
                new[key][i] = x
                self.save_twin(t, limits=new)
            v = t["limits"][key][i]
            return entry("Off" if v is None else f"{v:g}" if key != "hs_m" else f"{v:.1f}", on_done=done, expand=True, right=True)
        def chip(i):
            return ft.Container(T(LEVELS[i], 12, 6, f"o{i}" if i else "text", no_wrap=True), bgcolor=C[f"l{i}"] if i else C["section"], border_radius=4, height=26, width=126,
                                padding=ft.Padding.symmetric(horizontal=6), alignment=ft.Alignment.CENTER_LEFT)
        rows = [ft.Row([chip(0), T("Below all Level 1 limits", 13, c="soft", expand=True, text_align=ft.TextAlign.RIGHT)], spacing=8, height=44)] + \
               [ft.Row([chip(i + 1)] + [limit(k, i) for k in ("wind_kt", "gust_kt", "hs_m")], spacing=8, height=44) for i in range(3)]
        head = ft.Row([T("Level", 12, 6, "soft", width=126)] + [T(x, 12, 6, "soft", expand=True, no_wrap=True, text_align=ft.TextAlign.RIGHT) for x in ("Wind (kt)", "Gust (kt)", "Waves (m)")], spacing=8)

        def remove(e):
            def yes(e):
                self.close_dialog()
                self.safe(m.remove_twin, t["twin"])
                self.show()
            self.ask(f"Delete {t['name']}?", [T("Its settings and the weather sent to it are removed from this app. The twin itself is not changed.", 14)], "Delete", yes)
        return panel(f"{t['name']} settings", [
            ft.Row([select("Time step", list(STEP_NAMES.items()), lambda v: self.save_twin(t, step_minutes=v), STEP_NAMES[t["step_minutes"]], expand=True),
                    select("Time zone", ZONES, lambda v: self.save_twin(t, utc_offset=v), dict(ZONES)[int(t["utc_offset"])], expand=True)], spacing=10),
            ft.Column([T("Level limits", 14, 7), head] + rows, spacing=4, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)] +
            [self.twin_link(t["twin"])],
            [btn("Delete", remove, "flat")], expand=True, scroll=True, spacing=10)

    def twin_link(self, tid):
        """The link the twin opens to collect its weather."""
        link = f"http://localhost:{PORT}/twins/{tid}/weather"

        async def copy(e):
            await ft.Clipboard().set(link)
            self.say("Copied")
        return ft.Column([T("Use this link in the twin", 14, 7), ft.Row([T(link, 13, selectable=True, expand=True), btn("Copy", copy)], spacing=8)], spacing=4)

    def ask(self, title, body, yes_text, yes, width=380):
        """A question on top of the window. While it is open, messages show inside it."""
        self.note = T("", 13, 6, "text", visible=False)
        self.dialog = ft.AlertDialog(modal=True, bgcolor=C["panel"], shape=ft.RoundedRectangleBorder(radius=8, side=ft.BorderSide(1, C["outline"])), title=T(title, 18, 7),
                                     content=ft.Column(body + [self.note], tight=True, width=width, spacing=12, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                                     actions=[btn("Cancel", lambda e: self.close_dialog()), btn(yes_text, yes, "main")])
        self.page.show_dialog(self.dialog)

    def close_dialog(self):
        if self.dialog:
            self.dialog.open = False
            self.dialog.update()
            self.dialog = self.note = None

    def add_twin(self, e=None):
        new = dict(name="", step=60, zone=9)

        def draw():
            box.controls = [
                field("Name", new["name"], lambda v: new.update(name=v.strip())),
                ft.Row([select("Time step", list(STEP_NAMES.items()), put("step"), STEP_NAMES[new["step"]], expand=True), select("Time zone", ZONES, put("zone"), dict(ZONES)[new["zone"]], expand=True)], spacing=10),
                T("After adding, you get a link to use in the twin. It starts with the model's level limits; you can change them later.", 12, c="soft")]

        def put(key):
            def change(v):
                new[key] = v
                draw()
                box.update()
            return change

        def yes(e):
            got = self.safe(lambda: m.save_twin(new["name"], new["step"], new["zone"]))
            if got:
                self.close_dialog()
                self.twin, self.piece_data = got["twin"], None
                self.show()
                self.say(f"{got['name']} is added")
        box = ft.Column(tight=True, spacing=14, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        draw()
        self.ask("Add a twin", [box], "Add twin", yes, 460)

    def send_panel(self, t):
        p = self.piece
        labels = m.site_labels()
        opts = [((s, *k), f"Site {s} | {name}") for s in labels for k, name in self.choices(s, preview=False)]
        if not opts:
            return panel("Weather to send", [T("Add a site and run a scenario first.")], expand=True)
        if (p["site"], p["tag"], p["k"]) not in dict(opts):
            new = self.newest(self.site) if self.site else None
            start = (self.site, *new) if new else next((o for o, _ in opts if o[0] == self.site), opts[0][0])
            p["site"], p["tag"], p["k"] = start
            p["year"] = "2000" if p["tag"] == "real" else "0"
            self.piece_data = None

        def pick(o):
            p["site"], p["tag"], p["k"] = o
            real = p["tag"] == "real"
            if real != (p["year"].isdigit() and int(p["year"]) >= 1000):
                p["year"] = "2000" if real else "0"
            self.piece_data = None
            self.show()

        def put(key):
            def done(v):
                if v != p[key]:
                    p[key], self.piece_data = v, None
                    self.show()
            return done
        if self.piece_data is None and t:
            self.load_piece(t)
        d = self.piece_data if isinstance(self.piece_data, dict) else None
        bad = d and d.get("error")
        if d and not bad:
            lv = [r["level"] for r in d["weather"]]

            def draw(w, h):
                return [ui.rect(i / len(lv) * w, 0, (j - i) / len(lv) * w + 0.5, h, f"l{v}" if v else "section") for i, j, v in _runs(lv)]
            strip = drawing(draw, height=28)
            a, b = 0, len(lv)
            st = [s for s in d["storms"] if a <= s["closest_step"] < b]
            text = " | ".join([f"{s['storm']}, closest {nice(s['closest_local'])} local" for s in st[:2]]) or "No typhoon in this piece"
            if d["cut"]:
                text += f". Cut to {d['hours']} hours at the end of the year"
        else:
            strip, text = ft.Container(height=28, bgcolor=C["section"]), bad or "Loading"
        ready = bool(d and not bad)
        return panel("Weather to send", [
            select("Scenario", opts, pick, dict(opts)[(p["site"], p["tag"], p["k"])]),
            ft.Row([field("Year", p["year"], on_done=put("year"), expand=2), field("Start", p["start"], on_done=put("start"), expand=2), select("Length", LENGTHS, put("hours"), dict(LENGTHS)[p["hours"]], expand=3)], spacing=10),
            ft.Column([strip, T(text, 13, c="bad" if bad else "soft")], spacing=8, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
            ft.Column([btn("Send to twin", lambda e: self.send(t), "main", "route-export-iec", disabled=not ready), btn("Save as files", lambda e: self.save_files(t), disabled=not ready)], spacing=8, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)],
            expand=True, scroll=True)

    def what(self):
        p = self.piece
        return dict(label=p["site"], scenario=p["tag"], strength=p["k"], year=int(p["year"]), start=read_day(p["start"]), hours=p["hours"])

    def load_piece(self, t):
        self.piece_data = "busy"

        def work():
            try:
                got = m.twin_episode(t["twin"], **self.what())
            except m.ModelError as e:
                got = dict(error=str(e))
            except ValueError:
                got = dict(error="The year must be a number")
            self.piece_data = got
            if self.tab == "Connect":
                self.show()
        self.background(work)

    def send(self, t):
        r = self.safe(lambda: m.send(t["twin"], **self.what()))
        if r:
            if not server.on:                                   # the twin collects it from the API
                server.start()
            self.show()
            if server.on:
                self.say(f"Ready. {t['name']} can collect it now")
            else:
                self.say(server.problem or "The API did not start, so the twin cannot collect it", bad=True)

    def save_files(self, t):
        f = self.safe(lambda: m.save_episode(m.twin_episode(t["twin"], **self.what())))
        if f:
            self.say(f"Saved in weather/{f[0]}")


def head_cell_left(s):
    return T(s, 12, 6, "soft", expand=True)


def _runs(values):
    """[a, a, b] -> [(0, 2, a), (2, 3, b)]"""
    out, i = [], 0
    for j in range(1, len(values) + 1):
        if j == len(values) or values[j] != values[i]:
            out.append((i, j, values[i]))
            i = j
    return out


def read_day(text):
    """'14 Sep', '14 September', '14 Sep 06:00' or '09-14' -> what the model understands."""
    w = text.replace(",", " ").split()
    if len(w) >= 2 and w[0].isdigit():
        k = next((i for i, (n, _) in enumerate(MONTHS) if w[1].lower().startswith(n.lower())), None)
        if k is not None:
            return f"{k + 1:02d}-{int(w[0]):02d}" + (f" {w[2]}" if len(w) > 2 else "")
    return text


def main():
    ap = argparse.ArgumentParser(description="Weather app")
    ap.add_argument("--web", type=int, metavar="PORT", help="show the app in a browser on this port instead of a window")
    ap.add_argument("--no-api", action="store_true", help="do not start the API")
    args = ap.parse_args()
    if not args.no_api:
        server.start()
    kw = dict(view=None, host="127.0.0.1", port=args.web, no_cdn=True) if args.web else {}
    ft.run(Window, assets_dir=str(ui.ASSETS), **kw)


if __name__ == "__main__":
    main()
