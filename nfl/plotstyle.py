"""Blog figure style for the NFL notebooks: team colors, typography, headline/source frame, PNG export.

Kept separate from the NBA module on purpose; the look matches it so the two leagues' figures sit side by side.

    import plotstyle as ps
    ps.use("2025")
    fig, ax = plt.subplots(figsize=(8, 5))
    ...
    ps.frame(fig, "Headline that states the finding", "Grey subtitle saying what is plotted.")
    ps.save(fig, "file_name")          # nfl/figures/<season>/file_name.png at 200 dpi
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).parent / "figures"     # nfl/figures/<season>/<name>.png
_season = "2025"                                  # set by use(season)

INK, MUTED, FAINT, GRID, QBAND = "#1a1a1a", "#6b6b6b", "#cfcfcf", "#ececec", "#f6f6f6"

ACCENT = "#257de0"
# Game-shape colors in cluster order (Comeback, Close all game, Second-half pull-away, Early lead held, Steady
# runaway, Blowout): the NBA module's palette, so the same shape has the same color in both leagues.
SHAPES = ["#2550a0", "#008e9c", "#b8442f", "#d0952f", "#9a4fa8", "#6f8a2a"]


def use(season="2025"):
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
    source = source or f"Source: NFL play-by-play via nflverse (nflreadpy) · {_season} regular season"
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
    """0-60 minute x-axis with Q2 and Q4 lightly shaded."""
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 15, 30, 45, 60])
    for a, b in [(15, 30), (45, 60)]:
        ax.axvspan(a, b, color=QBAND, lw=0, zorder=0)
    if quarter_labels:
        for i, q in enumerate(["Q1", "Q2", "Q3", "Q4"]):
            ax.text(7.5 + 15 * i, 0.98, q, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=8.5, color=MUTED)
