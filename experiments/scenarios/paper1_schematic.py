# experiments/scenarios/paper1_schematic.py
"""
Paper 1's Fig 1: Akuse and the model's structure.

    python -m experiments.scenarios.paper1_figures schematic
    python -m experiments.scenarios.paper1_schematic            # the same figure

A: Akuse on the model's settlement grid (grids/<GRID_ID>): people per 25-m cell
   (GHS-POP 2025 on residence cells), the built-up area, rivers and canals, the
   wells and the borehole, schools and places of worship; the model's people and
   households; and Ghana, for location.
B: the model's processes. Transmission routes and infection form a loop
   (exposure, and shedding by infectious people); infection leads to illness in
   children, care-seeking and the household economy; the observation layer and
   the model's true infections, care-seeking and cash meet the calibration targets.

Written like the other figures of paper1_figures (PDF, 600-dpi TIFF, PNG), at
PLOS's full width, in Arial (Liberation Sans where Arial is missing; it has
Arial's metrics, so the layout is the same). Every line of text is measured and
wrapped to its box, so the drawing refuses text that would overflow. Needs only
the grid files.
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402

from experiments.scenarios.paper1_figures import (  # noqa: E402
    CM, FONT_PT, INK, INK2, LETTER_PT, MAX_WIDTH, MUTED, OUT, RAMP, save, style,
)

#: Ghana's border, Natural Earth 1:110m (public domain), lon/lat
GHANA = [(0.024, 11.019), (-0.05, 10.707), (0.368, 10.191), (0.366, 9.465), (0.461, 8.677), (0.712, 8.312),
         (0.491, 7.412), (0.57, 6.914), (0.837, 6.28), (1.06, 5.929), (-0.508, 5.343), (-1.064, 5.001),
         (-1.965, 4.71), (-2.856, 4.994), (-2.811, 5.389), (-3.244, 6.25), (-2.984, 7.38), (-2.562, 8.22),
         (-2.827, 9.642), (-2.964, 10.395), (-2.94, 10.963), (-1.203, 11.01), (-0.762, 10.937), (-0.439, 11.098)]

FILL = "#f6f5f2"          # every box: the light surface of the other figures
EDGE = "#cdcbc3"          # box outlines
RULE = "#dedcd5"          # rules inside boxes
WATER = RAMP[250]
WATER_DARK = RAMP[650]
LINE = 0.36               # line height of 8-pt text, cm
_TEXT_TO_PATH = TextToPath()
ROW = 0.38                # height of a route's row in the routes table, cm
GROUP_GAP = 0.1           # between the two groups of routes, cm
TARGETS_RULE_GAP = 0.18   # between the rule under the targets' title and the column headings, cm
PAD = 0.2                 # inner margin of a box, cm
TITLE_GAP = 0.06          # between a box's title and its text, cm
MATH = {"mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold", "mathtext.cal": "sans:italic"}   # cal: no search for a cursive font

# ---------------------------------------------------------------------------
# The words. Paragraphs are wrapped to their boxes; $\mathit{...}$ sets a name in italics.
# ---------------------------------------------------------------------------

PEOPLE = ("People and households",
          "11,476 people live in households placed in proportion to population. By day, they stay at home or "
          "go to school, a place of worship, their water source or another household. Each household has a "
          "water source, sanitation, animals and a wealth quintile.")
ROUTE_GROUPS = (("Human sources", ("In households", "In the community", "Drinking water")),
                ("Other sources", ("Animals", "Food", "Imported")))
#: the pathogens each route acts on (as in the model; main text, Transmission routes)
ROUTE_PATHOGENS = {"In households": (1, 1, 1), "In the community": (1, 0, 1), "Drinking water": (1, 0, 1),
                   "Animals": (0, 1, 1), "Food": (0, 1, 0), "Imported": (1, 0, 1)}
PATHOGENS = ("Rotavirus", "Campylobacter", "Cryptosporidium")
ROUTES_NOTE = ("Drinking water: sanitation carries the stools of infectious people to rivers, canals and wells "
               "(the catchment model).")
INFECTION_KEY = (("S", "susceptible"), ("E", "exposed"), ("I", "infectious"), ("R", "recovered"))
INFECTION_NOTE = "Susceptibility falls with each infection."
ILLNESS = ("Illness, in children under five",
           "An infection may cause diarrhoea, depending on the child's age and past infections. Severity sets "
           "the loss of health and the duration.")
CARE = ("Care-seeking, by parents",
        "Each day of illness, a parent with the cash for a visit seeks care or waits, weighing the cost against "
        "the risk of worsening (prospect theory). Care works at 80% of visits.")
ECONOMY = ("Household economy",
           "Earnings by wealth quintile, with income shocks and a cash buffer. Visits cost money and working "
           "time, and so does caring for an ill child.")
OBSERVATION = ("Observation layer",
               "The model records every infection. This layer replays MAL-ED's design on each child born during "
               "a run: a stool in each of the first 24 months of life and at 80% of episodes, positive only within "
               "a detection window after infection. It then counts infections and attributable episodes by "
               "MAL-ED's definitions.")
TARGETS_TITLE = "Calibration targets (41)"
TARGETS = (("MAL-ED birth cohorts (24)",
            "Detected infections and attributable episodes, by age and prior detection, for each pathogen"),
           ("Other studies (7)", "True infections in a Vellore cohort, route shares and carriage in adults"),
           ("2022 Ghana DHS (10)", "Care sought and money for treatment a big problem, by wealth quintile"))


# ---------------------------------------------------------------------------
# Text and drawing helpers (panel B is drawn in an axes whose data unit is 1 cm)
# ---------------------------------------------------------------------------

def _width_cm(s: str, size: float = FONT_PT, weight: str = "normal", style_: str = "normal") -> float:
    """Advance width of a line of text in cm (mathtext included), in the font the text is drawn in: the
    generic sans-serif family, i.e. the first of rcParams["font.sans-serif"] that is installed. Advance
    widths come from the font's metrics, so Arial and Liberation Sans give the same layout."""
    if not s.strip():
        return 0.0
    prop = FontProperties(family="sans-serif", size=size, weight=weight, style=style_)
    w, _, _ = _TEXT_TO_PATH.get_text_width_height_descent(s, prop, ismath="$" in s)
    return w / 72 * 2.54


def _check(lines, width: float, what: str, **kw) -> None:
    """Refuses a line wider than its box (SCHEMATIC_COLLECT=1 lists them all instead)."""
    for s in lines:
        w = _width_cm(s, **kw)
        if w > width + 1e-6:
            msg = f"{what}: {s!r} is {w:.2f} cm wide, more than {width:.2f} cm"
            if os.environ.get("SCHEMATIC_COLLECT"):
                print("OVERFLOW", msg)
            else:
                raise ValueError(msg)


def _wrap(text: str, width: float, **kw) -> list[str]:
    """Greedy wrap of a paragraph to a width in cm, measured in the figure's font."""
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}" if cur else word
        if cur and _width_cm(trial, **kw) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    _check(lines, width, text[:30], **kw)
    return lines


def _lines(ax, x, y, lines, *, color=INK, weight="normal", style_="normal", ha="left") -> float:
    """Lines from (x, y) downwards; returns the y below them."""
    for k, s in enumerate(lines):
        ax.text(x, y - k * LINE, s, ha=ha, va="top", color=color, fontsize=FONT_PT, fontweight=weight,
                fontstyle=style_, zorder=5)
    return y - len(lines) * LINE


def _box(ax, x, y, w, h):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=FILL, ec=EDGE,
                                lw=0.8, zorder=1))


def _text_box(ax, x, y_top, w, title: str, body: list[str]) -> None:
    """A box with a bold title and wrapped text, its height fitted to them."""
    _box(ax, x, y_top - _height(body), w, _height(body))
    _check([title], w - 2 * PAD, title, weight="bold")
    y = _lines(ax, x + PAD, y_top - PAD, [title], weight="bold")
    _lines(ax, x + PAD, y - TITLE_GAP, body)


def _height(body: list[str]) -> float:
    """Height of a box with a title and these lines."""
    return 2 * PAD + LINE + TITLE_GAP + len(body) * LINE - 0.06


def _arrow(ax, p0, p1, *, label: str | None = None, side: str = "right", lw=0.9):
    """A straight arrow; its label, if any, sits beside its middle (left/right of a vertical arrow,
    above/below a horizontal one)."""
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=0.36,head_width=0.17", color=INK2, lw=lw,
                                 mutation_scale=10, shrinkA=0, shrinkB=0, zorder=4))
    if label:
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        off = 0.12
        kw = dict(fontsize=FONT_PT, color=INK2, zorder=5)
        if side == "right":
            ax.text(mx + off, my, label, ha="left", va="center", **kw)
        elif side == "left":
            ax.text(mx - off, my, label, ha="right", va="center", **kw)
        elif side == "above":
            ax.text(mx, my + 0.07, label, ha="center", va="bottom", **kw)
        else:
            ax.text(mx, my - 0.07, label, ha="center", va="top", **kw)


# ---------------------------------------------------------------------------
# A: Akuse
# ---------------------------------------------------------------------------

#: people per cell, in classes: the distribution is skewed (median 0.5, 90th percentile 4.6)
PEOPLE_BOUNDS = (0.05, 0.5, 2.0, 5.0, 50.0)
PEOPLE_COLOURS = ("#e4e1d8", "#bcb8ad", "#85817a", "#3e3c38")
PEOPLE_LABELS = ("<0.5", "0.5\u20132", "2\u20135", "\u22655")   # the classes' ranges (en dash, >=)


def _grid(grid_id: str):
    from abm.environment.water_network import BOREHOLE, WELL, load_groundwater_points
    base = os.path.join("grids", grid_id)
    z = np.load(os.path.join(base, "grid.npz"), allow_pickle=True)
    with open(os.path.join(base, "grid_meta.json")) as f:
        meta = json.load(f)
    pop = np.load(os.path.join(base, "population.npz"))["population_2025"]
    names = {v: k for k, v in z["property_map"].item().items()}
    g = z["grid"]
    gw = load_groundwater_points(meta["bounds"], (meta["rows"], meta["cols"]))
    return {
        "pop": np.where(g[:, :, names["residences"]] == 1, pop, 0.0),
        "settlement": z["settlement"].astype(bool),
        "water": g[:, :, names["natural_water"]] == 1,
        "school": np.argwhere(g[:, :, names["school"]] == 1),
        "worship": np.argwhere(g[:, :, names["place_of_worship"]] == 1),
        "wells": np.array([(r, c) for r, c, k in gw if k == WELL]),
        "boreholes": np.array([(r, c) for r, c, k in gw if k == BOREHOLE]),
        "cell_m": float(meta["cell_size_m"]), "bounds": meta["bounds"], "shape": (meta["rows"], meta["cols"]),
    }


def _panel_a(fig, f, x: float, y: float, h: float, W: float, grid_id: str) -> None:
    """The map (height h cm, bottom-left at x, y), its legend, the people and Ghana; f maps cm to
    figure fractions."""
    d = _grid(grid_id)
    rows, cols = d["shape"]
    m = d["cell_m"]
    ext = (0, cols * m, 0, rows * m)
    w = h * cols / rows
    xy = lambda rc: ((rc[:, 1] + 0.5) * m, (rc[:, 0] + 0.5) * m)  # noqa: E731

    ax = fig.add_axes(f(x, y, w, h))
    ax.set_axis_off()
    cmap = ListedColormap(PEOPLE_COLOURS)
    norm = BoundaryNorm(PEOPLE_BOUNDS, cmap.N)
    ax.imshow(np.where(d["settlement"], 1.0, np.nan), origin="lower", extent=ext, cmap=ListedColormap([FILL]),
              interpolation="nearest", zorder=1)
    ax.imshow(np.ma.masked_less(d["pop"], PEOPLE_BOUNDS[0]), origin="lower", extent=ext, cmap=cmap, norm=norm,
              interpolation="nearest", zorder=2)
    ax.imshow(np.where(d["water"], 1.0, np.nan), origin="lower", extent=ext, cmap=ListedColormap([WATER]),
              interpolation="nearest", zorder=3)
    yy, xx = (np.arange(rows) + 0.5) * m, (np.arange(cols) + 0.5) * m
    ax.contour(xx, yy, d["settlement"].astype(float), levels=[0.5], colors=[INK2], linewidths=0.7, zorder=4)
    ax.add_patch(plt.Rectangle((0, 0), cols * m, rows * m, fill=False, ec=MUTED, lw=0.6, zorder=6))
    ax.scatter(*xy(d["school"]), marker="^", s=13, fc="white", ec=INK, lw=0.6, zorder=7)
    ax.scatter(*xy(d["worship"]), marker="s", s=11, fc="white", ec=INK, lw=0.6, zorder=7)
    ax.scatter(*xy(d["wells"]), marker="o", s=14, fc=WATER_DARK, ec="white", lw=0.5, zorder=8)
    ax.scatter(*xy(d["boreholes"]), marker="D", s=12, fc=WATER_DARK, ec="white", lw=0.5, zorder=8)
    ax.text(0.83 * cols * m, 0.90 * rows * m, "Volta River", color=WATER_DARK, fontsize=FONT_PT,
            fontstyle="italic", ha="center", va="center", rotation=-12, zorder=9)
    x0, y0 = 0.035 * cols * m, 0.07 * rows * m
    ax.plot([x0, x0 + 1000], [y0, y0], color=INK, lw=1.2, solid_capstyle="butt", zorder=9)
    ax.text(x0 + 500, y0 + 90, "1 km", ha="center", va="bottom", fontsize=FONT_PT, color=INK, zorder=9)
    xn, yn = 0.05 * cols * m, 0.70 * rows * m
    ax.annotate("", xy=(xn, yn + 650), xytext=(xn, yn), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9),
                zorder=9)
    ax.text(xn, yn + 700, "N", ha="center", va="bottom", fontsize=FONT_PT, fontweight="bold", zorder=9)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")

    # the legend: a box with a title, the symbols, then people per cell
    xb, wb = x + w + 0.3, 3.8
    bx = fig.add_axes(f(xb, y, wb, h))
    bx.set_axis_off()
    bx.set_zorder(-1)                                # under the legend and the colour bar
    bx.set_xlim(0, wb)
    bx.set_ylim(0, h)
    bx.add_patch(FancyBboxPatch((0, 0), wb, h, boxstyle="round,pad=0,rounding_size=0.12", fc=FILL, ec=EDGE,
                                lw=0.8))
    _check(["Legend"], wb - 2 * PAD, "legend", weight="bold")
    ytop = _lines(bx, wb / 2, h - PAD, ["Legend"], weight="bold", ha="center") - 0.12
    lg = fig.add_axes(f(xb, y + ytop - 2.6, wb, 2.6))
    lg.set_axis_off()
    handles = [Patch(fc=FILL, ec=INK2, lw=0.7, label="Built-up area"),
               Patch(fc=WATER, ec="none", label="Rivers and canals"),
               Line2D([], [], ls="", marker="o", ms=4.2, mfc=WATER_DARK, mec="white", mew=0.5, label="Wells"),
               Line2D([], [], ls="", marker="D", ms=3.8, mfc=WATER_DARK, mec="white", mew=0.5, label="Borehole"),
               Line2D([], [], ls="", marker="^", ms=4.4, mfc="white", mec=INK, mew=0.6, label="Schools"),
               Line2D([], [], ls="", marker="s", ms=3.8, mfc="white", mec=INK, mew=0.6, label="Places of worship")]
    lg.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1), frameon=False, fontsize=FONT_PT,
              handlelength=1.3, handleheight=0.9, borderaxespad=0, labelspacing=0.42, handletextpad=0.6)
    # people per cell: one swatch per class, each labelled with its range
    wc, hc = 3.2, 0.26
    cax = fig.add_axes(f(xb + (wb - wc) / 2, y + 0.68, wc, hc))
    cax.set_axis_off()
    cax.set_xlim(0, len(PEOPLE_COLOURS))
    cax.set_ylim(0, 1)
    for k, (colour, label) in enumerate(zip(PEOPLE_COLOURS, PEOPLE_LABELS)):
        cax.add_patch(plt.Rectangle((k, 0), 1, 1, fc=colour, ec="none"))
        _check([label], wc / len(PEOPLE_COLOURS) - 0.08, "people class")
        cax.text(k + 0.5, -0.3, label, ha="center", va="top", fontsize=FONT_PT, color=INK2)
    _check(["People per 25-m cell, 2025"], wb - 2 * PAD, "people classes")
    cax.text(len(PEOPLE_COLOURS) / 2, 1.35, "People per 25-m cell, 2025", ha="center", va="bottom",
             fontsize=FONT_PT, color=INK)

    # the people, and Ghana below them
    xp = xb + wb + 0.3
    wp = W - xp - 0.1
    tx = fig.add_axes(f(xp, y, wp, h))
    tx.set_axis_off()
    tx.set_xlim(0, wp)
    tx.set_ylim(0, h)
    title, body = PEOPLE
    _check([title], wp, title, weight="bold")
    yb = _lines(tx, 0, h, [title], weight="bold")
    yb = _lines(tx, 0, yb - TITLE_GAP, _wrap(body, wp))
    gh = yb - 0.3                                    # height left for Ghana
    gw = gh * 4.7 / 6.6                              # its aspect (lon/lat span of the axes below)
    loc = fig.add_axes(f(xp + (wp - gw) / 2, y, gw, gh))
    loc.set_axis_off()
    loc.add_patch(Polygon(GHANA, closed=True, fc=FILL, ec=INK2, lw=0.7))
    minx, miny, xs, ys = d["bounds"]
    lon, lat = minx + cols * xs / 2, miny + rows * ys / 2
    loc.scatter([lon], [lat], s=14, color=INK, zorder=3)
    loc.set_xlim(-3.4, 1.3)
    loc.set_ylim(4.6, 11.2)
    loc.set_aspect("equal", anchor="S")
    loc.text(lon - 0.3, lat, "Akuse", ha="right", va="center", fontsize=FONT_PT, color=INK)
    loc.text(0.75, 10.4, "Ghana", ha="left", va="center", fontsize=FONT_PT, color=INK2)


# ---------------------------------------------------------------------------
# B: the processes
# ---------------------------------------------------------------------------

def _chain(ax, x, y, vy) -> None:
    """S -> E -> I -> R centred on x at height y, an arc from R back to E (reinfection), and V at height vy
    above S, for the Rotavirus vaccine."""
    step = 0.6
    xs = [x + (k - 1.5) * step for k in range(4)]
    for k, lab in enumerate("SEIR"):
        ax.text(xs[k], y, lab, ha="center", va="center", fontsize=FONT_PT, fontweight="bold", color=INK, zorder=5)
    head = "-|>,head_length=0.26,head_width=0.12"
    for k in range(3):
        ax.add_patch(FancyArrowPatch((xs[k] + 0.13, y), (xs[k + 1] - 0.13, y), arrowstyle=head, mutation_scale=8,
                                     color=INK2, lw=0.7, shrinkA=0, shrinkB=0, zorder=4))
    ax.add_patch(FancyArrowPatch((xs[3], y - 0.17), (xs[1], y - 0.17), connectionstyle="arc3,rad=-0.45",
                                 arrowstyle=head, mutation_scale=8, color=INK2, lw=0.7, shrinkA=0, shrinkB=0,
                                 zorder=4))
    ax.text((xs[1] + xs[3]) / 2, y - 0.52, "reinfection", ha="center", va="top", fontsize=FONT_PT, color=INK2,
            zorder=5)
    ax.text(xs[0], vy, "V", ha="center", va="center", fontsize=FONT_PT, fontweight="bold", color=INK, zorder=5)
    ax.add_patch(FancyArrowPatch((xs[0], y + 0.17), (xs[0], vy - 0.17), arrowstyle="<|-|>,head_length=0.22,"
                                 "head_width=0.11", mutation_scale=8, color=INK2, lw=0.7, shrinkA=0, shrinkB=0,
                                 zorder=4))
    ax.text(xs[0] + 0.18, vy, r"$\mathit{Rotavirus}$ vaccine", ha="left", va="center", fontsize=FONT_PT,
            color=INK2, zorder=5)


def _layout(W: float) -> dict:
    """Columns and heights of panel B, in cm, from the text it holds."""
    L = {}
    L["gap12"], L["gap23"] = 1.28, 0.5
    L["x1"], L["w1"] = 0.42, 8.65                        # transmission routes
    L["x2"], L["w2"] = L["x1"] + L["w1"] + L["gap12"], 3.3   # infection
    L["x3"] = L["x2"] + L["w2"] + L["gap23"]             # illness, care-seeking, economy
    L["w3"] = W - L["x3"]
    inner3 = L["w3"] - 2 * PAD
    L["illness"] = _wrap(ILLNESS[1], inner3)
    L["care"] = _wrap(CARE[1], inner3)
    L["economy"] = _wrap(ECONOMY[1], inner3)
    L["routes_note"] = _wrap(ROUTES_NOTE, L["w1"] - 2 * PAD)
    L["infection_note"] = _wrap(INFECTION_NOTE, L["w2"] - 2 * PAD)
    # the routes box: title, the pathogens, two groups of three routes, the note
    n_routes = sum(len(r) for _, r in ROUTE_GROUPS)
    L["h1"] = (2 * PAD + LINE + TITLE_GAP + LINE + 0.12 + len(ROUTE_GROUPS) * LINE + n_routes * ROW
               + GROUP_GAP * (len(ROUTE_GROUPS) - 1) + 0.1 + len(L["routes_note"]) * LINE)
    # the observation layer runs under the routes and part of the infection box
    L["xo"], L["wo"] = L["x1"], L["x2"] + 1.25 - L["x1"]
    L["obs"] = _wrap(OBSERVATION[1], L["wo"] - 2 * PAD)
    g3 = 0.62
    stack = _height(L["illness"]) + _height(L["care"]) + _height(L["economy"]) + 2 * g3
    left = L["h1"] + 1.0 + _height(L["obs"])
    if stack < left:                                    # stretch the gaps of the right-hand stack
        g3 += (left - stack) / 2
        stack = left
    L["g3"] = g3
    L["g12"] = stack - L["h1"] - _height(L["obs"])      # between the routes and the observation layer
    L["upper"] = stack
    # the targets
    L["gT"] = 0.85
    xs = [L["x1"], 7.9, 13.5, W]
    L["tcols"] = [(xs[k], xs[k + 1]) for k in range(3)]
    L["tbody"] = [_wrap(body, b - a - 2 * PAD) for (a, b), (_, body) in zip(L["tcols"], TARGETS)]
    L["hT"] = (2 * PAD + LINE + 0.07 + TARGETS_RULE_GAP + LINE + TITLE_GAP
               + max(len(b) for b in L["tbody"]) * LINE - 0.06)
    L["H"] = L["upper"] + L["gT"] + L["hT"]
    return L


def _panel_b(ax, W: float, L: dict) -> None:
    H = L["H"]
    top = H
    x1, w1, x2, w2, x3, w3 = L["x1"], L["w1"], L["x2"], L["w2"], L["x3"], L["w3"]
    h1 = L["h1"]

    # --- transmission routes: which route acts on which pathogen ---------------------------------
    _box(ax, x1, top - h1, w1, h1)
    y = _lines(ax, x1 + PAD, top - PAD, ["Transmission routes"], weight="bold") - TITLE_GAP
    lab_w = 2.2
    hw = [_width_cm(p, style_="italic") for p in PATHOGENS]
    spare = (w1 - 2 * PAD - lab_w - sum(hw)) / 3
    if spare < 0.3:
        raise ValueError(f"the pathogen columns are too narrow ({spare:.2f} cm between names)")
    cx, xc = [], x1 + PAD + lab_w
    for wk in hw:
        cx.append(xc + (wk + spare) / 2)
        xc += wk + spare
    for k, p in enumerate(PATHOGENS):
        ax.text(cx[k], y, p, ha="center", va="top", fontsize=FONT_PT, fontstyle="italic", color=INK, zorder=5)
    y -= LINE + 0.06
    ax.plot([x1 + PAD, x1 + w1 - PAD], [y, y], color=RULE, lw=0.8, zorder=3)
    y -= 0.06
    rows_y = {}
    for g, (group, routes) in enumerate(ROUTE_GROUPS):
        if g:
            y -= GROUP_GAP
        _check([group], lab_w + spare / 2 - 0.15, "route group")    # clear of the first pathogen's column
        ax.text(x1 + PAD, y, group, ha="left", va="top", fontsize=FONT_PT, color=INK2, zorder=5)
        y -= LINE
        for r in routes:
            yc = y - ROW / 2
            rows_y[r] = yc
            _check([r], lab_w + spare / 2 - 0.15, "route")      # clear of the first column's dots
            ax.text(x1 + PAD + 0.15, yc, r, ha="left", va="center", fontsize=FONT_PT, color=INK, zorder=5)
            for k in range(3):
                if ROUTE_PATHOGENS[r][k]:
                    ax.scatter([cx[k]], [yc], s=22, color=INK2, zorder=5)
            y -= ROW
    y -= 0.1
    ax.plot([x1 + PAD, x1 + w1 - PAD], [y + 0.04, y + 0.04], color=RULE, lw=0.8, zorder=3)
    _lines(ax, x1 + PAD, y - 0.02, L["routes_note"], color=INK2)
    group1 = [rows_y[r] for r in ROUTE_GROUPS[0][1]]

    # --- infection --------------------------------------------------------------------------------
    _box(ax, x2, top - h1, w2, h1)
    y = _lines(ax, x2 + PAD, top - PAD, ["Infection"], weight="bold")
    _check(["for each pathogen"], w2 - 2 * PAD, "infection")
    y = _lines(ax, x2 + PAD, y - TITLE_GAP, ["for each pathogen"], color=INK2)
    yv = y - 0.24
    ychain = yv - 0.6
    _chain(ax, x2 + w2 / 2 - 0.08, ychain, yv)
    y = ychain - 0.86
    for letter, word in INFECTION_KEY:
        ax.text(x2 + PAD, y, letter, ha="left", va="top", fontsize=FONT_PT, fontweight="bold", color=INK, zorder=5)
        ax.text(x2 + PAD + 0.3, y, word, ha="left", va="top", fontsize=FONT_PT, color=INK, zorder=5)
        y -= LINE
    y = _lines(ax, x2 + PAD, y - 0.06, L["infection_note"])
    if y < top - h1 + PAD - 0.05:
        raise ValueError(f"the infection box overflows by {top - h1 + PAD - y:.2f} cm")

    # the loop: exposure from every route, shedding into the routes that people feed
    yshed = sum(group1) / len(group1)
    yexp = min(ychain, rows_y["Animals"])
    _arrow(ax, (x2, yshed), (x1 + w1, yshed), label="shedding", side="above")
    _arrow(ax, (x1 + w1, yexp), (x2, yexp), label="exposure", side="below")

    # --- illness, care-seeking and the economy ---------------------------------------------------
    g3 = L["g3"]
    hI, hC, hE = _height(L["illness"]), _height(L["care"]), _height(L["economy"])
    yI = top
    yC = yI - hI - g3
    yE = yC - hC - g3
    _text_box(ax, x3, yI, w3, ILLNESS[0], L["illness"])
    _text_box(ax, x3, yC, w3, CARE[0], L["care"])
    _text_box(ax, x3, yE, w3, ECONOMY[0], L["economy"])
    _arrow(ax, (x2 + w2, yI - hI / 2), (x3, yI - hI / 2))
    a, b = x3 + w3 * 0.3, x3 + w3 * 0.7
    _arrow(ax, (a, yI - hI), (a, yC), label="episodes", side="left")
    _arrow(ax, (b, yC), (b, yI - hI), label="treatment", side="right")
    _arrow(ax, (a, yC - hC), (a, yE), label="costs", side="left")
    _arrow(ax, (b, yE), (b, yC - hC), label="cash", side="right")

    # --- observation layer and targets -------------------------------------------------------------
    hO = _height(L["obs"])
    yO = top - L["upper"] + hO                       # top of the observation layer
    _text_box(ax, L["xo"], yO, L["wo"], OBSERVATION[0], L["obs"])
    xi = x2 + 0.55
    _arrow(ax, (xi, top - h1), (xi, yO), label="infections and episodes", side="left")
    yT = top - L["upper"] - L["gT"]                  # top of the targets
    xt = x2 + w2 - 0.55
    _arrow(ax, (xt, top - h1), (xt, yT))
    ax.text(xt - 0.12, (yO - hO + yT) / 2 + 0.55, "true\ninfections", ha="right", va="center", fontsize=FONT_PT,
            color=INK2, linespacing=1.1, zorder=5)
    xo = L["xo"] + L["wo"] * 0.55
    _arrow(ax, (xo, yO - hO), (xo, yT), label="detected", side="right")
    xe = x3 + w3 * 0.5
    (a1, b1), (a2, b2), (a3, b3) = L["tcols"]
    if not (a1 < xo < b1 and a2 < xt < b2 and a3 < xe < b3):
        raise ValueError("an arrow misses its column of targets")
    _arrow(ax, (xe, yE - hE), (xe, yT), label="care sought, cash", side="left")

    hT = L["hT"]
    x_left, x_right = L["tcols"][0][0], L["tcols"][-1][1]
    _box(ax, x_left, yT - hT, x_right - x_left, hT)
    y = _lines(ax, (x_left + x_right) / 2, yT - PAD, [TARGETS_TITLE], weight="bold", ha="center")
    y -= 0.07
    ax.plot([x_left + PAD, x_right - PAD], [y, y], color=RULE, lw=0.8, zorder=3)
    y -= TARGETS_RULE_GAP
    for k, ((a, b), (head, _), body) in enumerate(zip(L["tcols"], TARGETS, L["tbody"])):
        if k:
            ax.plot([a, a], [yT - hT + PAD, y + 0.02], color=RULE, lw=0.8, zorder=3)
        _check([head], b - a - 2 * PAD, head, weight="bold")
        yy = _lines(ax, (a + b) / 2, y, [head], weight="bold", ha="center")
        _lines(ax, (a + b) / 2, yy - TITLE_GAP, body, ha="center")


def fig_schematic(out: str = OUT, grid_id: str | None = None) -> list[str]:
    if grid_id is None:
        from experiments.scenarios.common import GRID_ID
        grid_id = GRID_ID
    W = MAX_WIDTH / CM                                   # 19.05 cm
    with plt.rc_context(MATH):
        L = _layout(W)
        hA, gapAB, top, bottom = 4.85, 0.5, 0.05, 0.03
        H = top + hA + gapAB + L["H"] + bottom
        fig = plt.figure(figsize=(W * CM, H * CM))
        f = lambda x, y, w, h: [x / W, y / H, w / W, h / H]  # noqa: E731
        yA = bottom + L["H"] + gapAB
        _panel_a(fig, f, 0.42, yA, hA, W, grid_id)
        fig.text(0.0, (yA + hA) / H, "A", fontsize=LETTER_PT, fontweight="bold", va="top", ha="left")
        ax = fig.add_axes(f(0, bottom, W, L["H"]))
        ax.set_axis_off()
        ax.set_xlim(0, W)
        ax.set_ylim(0, L["H"])
        _panel_b(ax, W, L)
        fig.text(0.0, (bottom + L["H"]) / H, "B", fontsize=LETTER_PT, fontweight="bold", va="top", ha="left")
        return save(fig, "fig1_schematic", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="paper 1's Fig 1")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    style()
    print(fig_schematic(out=args.out))
