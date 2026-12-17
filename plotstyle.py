"""Blog figure style shared by the notebooks: team colors, typography, headline/source frame, PNG export.

    import plotstyle as ps
    ps.use()
    fig, ax = plt.subplots(figsize=(8, 5))
    ...
    ps.frame(fig, "Headline that states the finding", "Grey subtitle saying what is plotted.")
    ps.save(fig, "file_name")          # figures/file_name.png at 200 dpi
"""
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import offset_copy

FIG_DIR = Path(__file__).parent / "figures"     # figures/<season>/<name>.png
_season = "2025-26"                               # set by use(season)

INK, MUTED, FAINT, GRID, QBAND = "#1a1a1a", "#6b6b6b", "#cfcfcf", "#ececec", "#f6f6f6"

# Primary team colors, picked to read on white. CHA (teal) and PHX (orange) use their signature color
# instead of a near-black purple. UTA's 2025 "Mountain Purple" has no published hex; sampled from team art.
TEAM = defaultdict(lambda: MUTED, {  # unknown abbreviations fall back to grey
    "ATL": "#E03A3E", "BOS": "#007A33", "BKN": "#000000", "CHA": "#00788C", "CHI": "#CE1141",
    "CLE": "#860038", "DAL": "#00538C", "DEN": "#0E2240", "DET": "#C8102E", "GSW": "#1D428A",
    "HOU": "#CE1141", "IND": "#002D62", "LAC": "#C8102E", "LAL": "#552583", "MEM": "#5D76A9",
    "MIA": "#98002E", "MIL": "#00471B", "MIN": "#0C2340", "NOP": "#0C2340", "NYK": "#006BB6",
    "OKC": "#007AC1", "ORL": "#0077C0", "PHI": "#006BB6", "PHX": "#E56020", "POR": "#E03A3E",
    "SAC": "#5A2D81", "SAS": "#000000", "TOR": "#CE1141", "UTA": "#5B2B82", "WAS": "#002B5C",
    # franchises' older names, for seasons back to 1996-97
    "SEA": "#00653A", "VAN": "#00B2A9", "NJN": "#002A60", "CHH": "#00778B", "NOH": "#00778B", "NOK": "#00778B",
})

ACCENT = "#257de0"
# Game-shape colors, in cluster order (Comeback, Close all game, Second-half pull-away, Early lead held,
# Steady runaway, Blowout). Every option passes the colorblind checks for adjacent stacked segments;
# colors below 3:1 contrast on white always carry text labels. Picked: hardwood, which also keeps every pair
# (not just neighbors) apart for full-color readers, since legends and line charts show all six at once.
SHAPE_PALETTES = {
    "hardwood": ["#2550a0", "#008e9c", "#b8442f", "#d0952f", "#9a4fa8", "#6f8a2a"],   # court and earth
    "categorical": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
    "softened": ["#2f6fb8", "#e0692a", "#1a9e8a", "#d39b16", "#a8559e", "#4f8a2c"],
    "jersey": ["#1d4fd1", "#d6253b", "#e8a90e", "#0a8a4a", "#7240b0", "#f26b1d"],
    "editorial": ["#3f6db5", "#c8613f", "#12919f", "#c9962a", "#8c5a9e", "#5e9a55"],
    "vivid": ["#5D69B1", "#E58606", "#52BCA3", "#CC61B0", "#99C945", "#00809a"],
    "sunset_sea": ["#355c9a", "#e1803a", "#1aa08c", "#7e5aa6", "#d4577a", "#86b03a"],
}
SHAPES = SHAPE_PALETTES["hardwood"]
DIVERGING = LinearSegmentedColormap.from_list("red_grey_blue", ["#ec4647", "#efefef", "#257de0"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
def sgn(v, digits=0):
    """'+3', '−3' (true minus sign), and plain '0' for zero."""
    s = f"{v:+.{digits}f}"
    return "0" if float(s) == 0 else s.replace("-", "\u2212")


signed = FuncFormatter(lambda v, _: sgn(v, 0 if float(v).is_integer() else 1))
HALO = [pe.withStroke(linewidth=3, foreground="white")]  # keeps labels readable on top of lines


def ink_on(color):
    """INK or white, whichever reads better on a fill of `color`."""
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    lin = [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in to_rgb(color)]
    return "white" if (1.05) / (lum(lin) + 0.05) > (lum(lin) + 0.05) / (0.0137 + 0.05) else INK


def use(season="2025-26"):
    """Apply the style; `season` labels the source line and picks the figures/<season>/ folder."""
    global _season
    _season = season
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],  # DejaVu fills missing glyphs (→)
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.edgecolor": FAINT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 200, "figure.facecolor": "white",
        "figure.constrained_layout.use": True,
    })


def frame(fig, headline, sub=None, source=None, legend=None, ncols=None):
    """Bold headline + grey subtitle (+ optional legend row) above the plot, source line below.

    The plot area shrinks to fit. `legend` is a list of artists/handles with labels.
    """
    source = source or f"Source: NBA play-by-play via nba_api · {_season} regular season"
    w, h = fig.get_size_inches()
    head = textwrap.wrap(headline, int((w - 0.3) * 8.3), break_on_hyphens=False)
    subl = textwrap.wrap(sub, int((w - 0.3) * 12.5), break_on_hyphens=False) if sub else []
    top = 0.15 + 0.26 * len(head) + 0.2 * len(subl) + 0.2
    if legend:
        ncols = ncols or len(legend)
        leg = fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.08 / w, 1 - (top - 0.08) / h),
                         ncols=ncols, handlelength=1.4, columnspacing=1.6, fontsize=9.5)
        leg.set_in_layout(False)
        top += 0.27 * -(-len(legend) // ncols) + 0.08
    fig.get_layout_engine().set(rect=(0, 0.32 / h, 1, 1 - (top + 0.32) / h))
    fig.text(0.15 / w, 1 - 0.15 / h, "\n".join(head), ha="left", va="top", fontsize=15, weight="bold", color=INK)
    if subl:
        fig.text(0.15 / w, 1 - (0.2 + 0.26 * len(head)) / h, "\n".join(subl), ha="left", va="top",
                 fontsize=10.5, color=MUTED, linespacing=1.35)
    fig.text(0.15 / w, 0.1 / h, source, ha="left", va="bottom", fontsize=8, color=MUTED)


def save(fig, name):
    out = FIG_DIR / _season
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")


def minute_axis(ax, quarter_labels=True):
    """0-48 minute x-axis with Q2 and Q4 lightly shaded."""
    ax.set_xlim(0, 48)
    ax.set_xticks([0, 12, 24, 36, 48])
    for a, b in [(12, 24), (36, 48)]:
        ax.axvspan(a, b, color=QBAND, lw=0, zorder=0)
    if quarter_labels:
        for i, q in enumerate(["Q1", "Q2", "Q3", "Q4"]):
            ax.text(6 + 12 * i, 0.98, q, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=8.5, color=MUTED)


def team_swatches(ax, teams):
    """Team names on the y-axis (positions 0..n-1), each with a square of its team color beside it."""
    ax.set_yticks(range(len(teams)), teams)
    ax.tick_params(axis="y", pad=13, labelcolor=INK)
    ax.autoscale(False)
    at = offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=-7, units="points")
    ax.scatter(np.zeros(len(teams)), range(len(teams)), transform=at, marker="s", s=36,
               c=[TEAM[t] for t in teams], clip_on=False, zorder=5, linewidths=0)


def place_labels(ax, xs, ys, labels, avoid=(), **text_kw):
    """Label scatter points, trying offsets around each until the label overlaps no earlier label or point.

    `avoid`: other artists (annotations, corner notes) that labels must not cover. Returns the labels.

    ponytail: greedy, first fit. If it ever fails on a dense plot, adjustText is the upgrade.
    """
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.c_[xs, ys])
    rad = 7 * fig.dpi / 72
    taken = [(x - rad, y - rad, x + rad, y + rad) for x, y in pts]
    taken += [(b.x0, b.y0, b.x1, b.y1) for b in (a.get_window_extent(r) for a in avoid)]
    hit = lambda b: any(b.x0 < c and b.x1 > a and b.y0 < d and b.y1 > bb for a, bb, c, d in taken)
    tries = [(7, 3, "left"), (7, -11, "left"), (-7, 3, "right"), (-7, -11, "right"),
             (0, 9, "center"), (0, -17, "center"), (12, -4, "left"), (-12, -4, "right")]
    out = []
    for x, y, s in zip(xs, ys, labels):
        for dx, dy, ha in tries:
            t = ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                            fontsize=8.5, color=INK, **text_kw)
            t.set_in_layout(False)
            b = t.get_window_extent(r)
            if not hit(b):
                break
            t.remove()
        else:  # nothing fit: keep the first spot
            t = ax.annotate(s, (x, y), xytext=tries[0][:2], textcoords="offset points", fontsize=8.5,
                            color=INK, **text_kw)
            t.set_in_layout(False)
            b = t.get_window_extent(r)
        taken.append((b.x0, b.y0, b.x1, b.y1))
        out.append(t)
    return out
