"""The look of the window: colours for Day, Dusk and Night, and the small parts every screen is built from."""
from pathlib import Path

import flet as ft
import flet.canvas as cv

ASSETS = Path(__file__).resolve().parent / "assets"
FONTS = {"NS4": "fonts/NotoSans-Regular.ttf", "NS6": "fonts/NotoSans-SemiBold.ttf", "NS7": "fonts/NotoSans-Bold.ttf"}

PALETTES = {
    "Day": dict(panel="#fcfcfc", bg="#f7f7f7", section="#eeeeee", outline="#dddddd", divider="#dddddd", text="#1f1f1f", soft="#525252",
                ok="#188100", bad="#b3261e", field="#ffffff", line="#bbbbbb", main="#183a61", on_main="#e6f0fd", sel="#285388", on_sel="#ffffff",
                tab="#e2eefc", tab_line="#a8cbf2", on_tab="#183a61", gust="#4a7396", real="#4d5f73",
                l1="#b4c9df", l2="#ffdb42", l3="#f08a24", o1="#1f1f1f", o2="#1f1f1f", o3="#1f1f1f", alert="#c79a00"),
    "Dusk": dict(panel="#242424", bg="#141414", section="#1b1b1b", outline="#303030", divider="#3e3e3e", text="#f2f2f2", soft="#c2c2c2",
                 ok="#2fa81a", bad="#ff8a80", field="#3a3a3a", line="#555555", main="#94c2fd", on_main="#192534", sel="#4e709a", on_sel="#ffffff",
                 tab="#1c2c40", tab_line="#4e709a", on_tab="#b3d3fb", gust="#7f9db9", real="#a3b1c0",
                 l1="#3f5570", l2="#d6a915", l3="#dd7a1c", o1="#ececec", o2="#141414", o3="#141414", alert="#d6a915"),
    "Night": dict(panel="#150f09", bg="#000000", section="#0d0907", outline="#43301f", divider="#3d2a1c", text="#ffcda6", soft="#e3ad85",
                  ok="#22a822", bad="#ff8f70", field="#0a0705", line="#6b4b36", main="#4a3223", on_main="#ffcda6", sel="#1d3a2e", on_sel="#93e6c3",
                  tab="#152820", tab_line="#2b5a47", on_tab="#93e6c3", gust="#cf9468", real="#a87650",
                  l1="#33483d", l2="#6e4f00", l3="#8a3b00", o1="#ffcda6", o2="#ffdcb8", o3="#ffdcc4", alert="#d69a10"),
}
C = dict(PALETTES["Day"])


def use_palette(name):
    C.clear()
    C.update(PALETTES[name])


# ------------------------------------------------------------------------------------------------ text, icons
def T(s, size=14, w=4, c="text", **k):
    return ft.Text(str(s), style=ft.TextStyle(size=size, font_family=f"NS{w}", color=C[c], letter_spacing=0), **k)


def icon(name, size=20, c="text"):
    svg = (ASSETS / "icons" / f"{name}.svg").exists()                      # a sharper .svg of the same name is used when it is there
    return ft.Image(f"icons/{name}.{'svg' if svg else 'png'}", width=size, height=size, color=C[c], filter_quality=ft.FilterQuality.MEDIUM)


def dot(c, size=9):
    return ft.Container(width=size, height=size, border_radius=size, bgcolor=C[c])


def gap(w=None, h=None):
    return ft.Container(width=w, height=h) if w or h else ft.Container(expand=True)


def ok(label=None):
    return ft.Row([icon("check-google", 18, "ok")] + ([T(label, 12, 6)] if label else []), spacing=4, tight=True)


# ------------------------------------------------------------------------------------------------ things to press
def btn(label, on_click, kind="normal", icon_name=None, expand=None, width=None, disabled=False, height=40):
    bg, fg, line = {"normal": ("field", "text", "line"), "main": ("main", "on_main", "main"), "flat": (None, "text", None)}[kind]
    row = ([icon(icon_name, 20, fg)] if icon_name else []) + [T(label, 15, 6, fg, no_wrap=True)]
    return ft.TextButton(ft.Row(row, spacing=8, tight=True, alignment=ft.MainAxisAlignment.CENTER), on_click=on_click, disabled=disabled, height=height,
                     expand=expand, width=width, opacity=0.4 if disabled else 1,
                     style=ft.ButtonStyle(bgcolor=C[bg] if bg else ft.Colors.TRANSPARENT, color=C[fg], padding=ft.Padding.symmetric(horizontal=14 if width is None else 4),
                                          side=ft.BorderSide(1, C[line]) if line else ft.BorderSide(0, ft.Colors.TRANSPARENT),
                                          shape=ft.RoundedRectangleBorder(radius=6)))


def icon_btn(name, tip, on_click, size=20):
    return ft.IconButton(icon(name, size), tooltip=tip, on_click=on_click, width=40, height=40, padding=0)


def seg(items, on, pick, width=None):
    """A row of choices; one is on. items: [(key, label)]"""
    cells = [ft.Container(T(label, 14, 6 if k == on else 4, "on_sel" if k == on else "text", no_wrap=True), expand=True, height=38, alignment=ft.Alignment.CENTER,
                          bgcolor=C["sel"] if k == on else None, ink=True, on_click=lambda e, k=k: pick(k)) for k, label in items]
    return ft.Container(ft.Row(cells, spacing=0), width=width, height=40, border=ft.Border.all(1, C["line"]), border_radius=6, bgcolor=C["field"],
                        clip_behavior=ft.ClipBehavior.ANTI_ALIAS)


def select(label, options, pick, value_text, expand=None, width=None):
    """A drop-down. options: [(key, text)]"""
    box = ft.Container(ft.Row([T(value_text, 14, 6, expand=True, no_wrap=True, overflow=ft.TextOverflow.ELLIPSIS), ft.Icon(ft.Icons.ARROW_DROP_DOWN, size=22, color=C["text"])], spacing=4),
                       height=40, padding=ft.Padding.only(left=12, right=6), border=ft.Border.all(1, C["line"]), border_radius=6, bgcolor=C["field"])
    menu = ft.PopupMenuButton(box, items=[ft.PopupMenuItem(T(t, 14), on_click=lambda e, k=k: pick(k), height=40) for k, t in options], padding=0, bgcolor=C["panel"],
                              tooltip="", menu_position=ft.PopupMenuPosition.UNDER)
    if label is None:
        return ft.Container(menu, expand=expand, width=width)
    return ft.Column([T(label, 12, c="soft"), menu], spacing=4, tight=True, expand=expand, width=width, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)


def entry(value, on_change=None, on_done=None, expand=None, width=None, right=False, hint=None):
    """A text box. on_change: at every key; on_done: when the person leaves it or presses Enter."""
    line = lambda c, w=1: ft.OutlineInputBorder(border_radius=6, side=ft.BorderSide(w, C[c]))           # noqa: E731
    done = (lambda e: on_done(e.control.value)) if on_done else None
    return ft.TextField(value=str(value), height=40, expand=expand, width=width, text_style=ft.TextStyle(size=14, font_family="NS6", color=C["text"], letter_spacing=0),
                        hint_text=hint, hint_style=ft.TextStyle(size=13, font_family="NS4", color=ft.Colors.with_opacity(0.55, C["soft"]), italic=True, letter_spacing=0), cursor_color=C["text"],
                        border={ft.ControlState.DEFAULT: line("line"), ft.ControlState.FOCUSED: line("sel", 2)}, filled=True, fill_color=C["field"],
                        content_padding=ft.Padding.symmetric(horizontal=12), text_align=ft.TextAlign.RIGHT if right else ft.TextAlign.LEFT,
                        on_change=(lambda e: on_change(e.control.value)) if on_change else None, on_blur=done, on_submit=done)


def field(label, value, on_change=None, on_done=None, expand=None, width=None, hint=None):
    return ft.Column([T(label, 12, c="soft"), entry(value, on_change, on_done, hint=hint)], spacing=4, tight=True, expand=expand, width=width,
                     horizontal_alignment=ft.CrossAxisAlignment.STRETCH)


def slider(label, value, lo, hi, step, show, on_move):
    """Moves in steps. show(value) -> the text at the right; on_move(value) while dragging."""
    text = T(show(value), 14, 7, width=64, text_align=ft.TextAlign.RIGHT)

    def moved(e):
        v = round(round(e.control.value / step) * step, 4)
        if show(v) != text.value:
            on_move(v)
            text.value = show(v)
            text.update()
    return ft.Row([T(label, 14, width=160), ft.Slider(value=min(hi, max(lo, value)), min=lo, max=hi, expand=True, active_color=C["sel"],
                                                       inactive_color=C["line"], thumb_color=C["sel"], padding=ft.Padding.symmetric(horizontal=8), on_change=moved), text], spacing=8, height=34)


def tick(on, on_change):
    return ft.Checkbox(value=on, on_change=lambda e: on_change(e.control.value), fill_color={ft.ControlState.SELECTED: C["sel"], ft.ControlState.DEFAULT: C["field"]},
                       check_color=C["on_sel"], border_side=ft.BorderSide(1.5, C["soft"]), width=24, height=24, scale=1.25)


# ------------------------------------------------------------------------------------------------ boxes
def panel(title, body, right=None, expand=None, width=None, icon_name=None, spacing=12, pad=12, scroll=False):
    head = ft.Container(ft.Row(([icon(icon_name, 20, "alert")] if icon_name else []) + [T(title, 15, 7, no_wrap=True, overflow=ft.TextOverflow.ELLIPSIS, expand=True)] + (right or []), spacing=8),
                        height=44, padding=ft.Padding.only(left=12, right=12), border=ft.Border.only(bottom=ft.BorderSide(1, C["divider"])))
    inner = ft.Column(body, spacing=spacing, expand=bool(expand), horizontal_alignment=ft.CrossAxisAlignment.STRETCH, scroll=ft.ScrollMode.AUTO if scroll else None)
    return ft.Container(ft.Column([head, ft.Container(inner, padding=pad, expand=bool(expand))], spacing=0, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                        bgcolor=C["panel"], border=ft.Border.all(1, C["outline"]), border_radius=8, expand=expand, width=width)


def line_row(cells, height=36, first=False, on_click=None):
    return ft.Container(ft.Row(cells, spacing=12), height=height, border=None if first else ft.Border.only(top=ft.BorderSide(1, C["divider"])),
                        ink=bool(on_click), on_click=on_click)


def pair(a, b, first=False, soft=True):
    return line_row([T(a, 13, c="soft" if soft else "text", expand=True), b if isinstance(b, ft.Control) else T(b, 13, 6)], 34, first)


def head_cell(s, width=None, expand=None):
    return T(s, 12, 6, "soft", width=width, expand=expand, text_align=ft.TextAlign.RIGHT if width else ft.TextAlign.LEFT, no_wrap=True)


def num_cell(s, width):
    return T(s, 13, width=width, text_align=ft.TextAlign.RIGHT)


def shares(pct, height):
    """Share of the hours per level, as one bar."""
    def draw(w, h):
        out, x = [], 0.0
        for v, c in zip(pct, ("section", "l1", "l2", "l3")):
            out.append(rect(x, 0, w * v / 100, h, c))
            x += w * v / 100
        return out
    return drawing(draw, height=height)


# ------------------------------------------------------------------------------------------------ drawing
def rect(x, y, w, h, c, opacity=1.0, radius=0):
    return cv.Rect(x, y, max(0.0, w), h, border_radius=radius or None, paint=ft.Paint(color=ft.Colors.with_opacity(opacity, C[c]) if opacity < 1 else C[c]))


def frame(x, y, w, h, c, width=2, radius=4):
    return cv.Rect(x, y, w, h, border_radius=radius, paint=ft.Paint(color=C[c], style=ft.PaintingStyle.STROKE, stroke_width=width))


def polyline(points, c, width=2, dash=None):
    el = [cv.Path.MoveTo(*points[0])] + [cv.Path.LineTo(*p) for p in points[1:]]
    return cv.Path(el, paint=ft.Paint(color=C[c], style=ft.PaintingStyle.STROKE, stroke_width=width, stroke_dash_pattern=dash, stroke_join=ft.StrokeJoin.ROUND))


def label(x, y, s, size=12, w=4, c="text", align="left"):
    """y is the middle of the text."""
    a = {"left": ft.Alignment.CENTER_LEFT, "center": ft.Alignment.CENTER, "right": ft.Alignment.CENTER_RIGHT}[align]
    return cv.Text(x, y, s, style=ft.TextStyle(size=size, font_family=f"NS{w}", color=C[c], letter_spacing=0), alignment=a)


def drawing(draw, height=None, expand=None, on_tap=None):
    """A canvas that is drawn again whenever its size changes. draw(width, height) -> shapes"""
    canvas = cv.Canvas(expand=True)

    def sized(e):
        canvas.data = (e.width, e.height)
        canvas.shapes = draw(e.width, e.height)
        canvas.update()
    canvas.on_resize = sized
    content = canvas
    if on_tap:
        content = ft.GestureDetector(canvas, on_tap_down=lambda e: canvas.data and on_tap(e.local_position.x, e.local_position.y, *canvas.data), mouse_cursor=ft.MouseCursor.CLICK)
    return ft.Container(content, height=height, expand=expand)
