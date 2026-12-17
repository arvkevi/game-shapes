"""Every NFL number quoted in the blog post "Six Ways an NBA Game Unfolds" (its NFL comparison), in post order.

    uv run nfl/post_stats.py      # a few seconds; needs nfl/data/nfl.db for 1999..2025 (see nfl/download.py)

The NBA side of the comparison is in the root post_stats.py. "Scaled" means each season's margins are multiplied by
(2025 points per game / that season's), then the game is sorted into the six frozen shapes again.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from curves import SHAPE_SEASONS, grid, load, nearest_shape, shape_centers

NAMES = ["Comeback", "Close all game", "Second-half pull-away", "Early lead, held", "Steady runaway", "Blowout"]
COMEBACK, CLOSE, PULL, EARLY, RUNAWAY, BLOWOUT = range(6)
CUR = SHAPE_SEASONS[-1]
S = shape_centers(len(NAMES)).to_numpy()

games = {s: load(s) for s in SHAPE_SEASONS}
ppg = {s: (g.home_pts + g.away_pts).mean() for s, (g, _) in games.items()}
rows = []
for s, (g, sc) in games.items():
    X = grid(g, sc).xs(True, level="won").to_numpy(float)   # decided games only: a tie has no winner's side
    rows.append(pd.DataFrame({"season": s, "raw": nearest_shape(X, S), "adj": nearest_shape(X * ppg[CUR] / ppg[s], S)}))
D = pd.concat(rows, ignore_index=True)
n_games = sum(len(g) for g, _ in games.values())

print(f"{n_games:,} regular-season games, {SHAPE_SEASONS[0]} to {CUR}; {len(D):,} decided "
      f"({n_games - len(D)} ties); about {len(D) / len(SHAPE_SEASONS):.0f} decided games a season")
for col in ("raw", "adj"):
    M = pd.DataFrame({s: np.bincount(d[col], minlength=6) / len(d) for s, d in D.groupby("season")}, index=NAMES).T
    doubt, lop = M[NAMES[COMEBACK]] + M[NAMES[CLOSE]], M[NAMES[RUNAWAY]] + M[NAMES[BLOWOUT]]
    move = (M.iloc[-5:].mean() - M.iloc[:5].mean()).abs()
    print(f"\n[{col}] {CUR}: in doubt (Comeback or Close all game) {doubt[CUR]:.1%}, rank "
          f"{int(doubt.rank(ascending=False)[CUR])} from the most of {len(M)}; Steady runaway or Blowout {lop[CUR]:.1%}, "
          f"rank {int(lop.rank(ascending=False)[CUR])} from the most")
    print(f"[{col}] {CUR}: {M.loc[CUR, NAMES[CLOSE]] / M.loc[CUR, NAMES[BLOWOUT]]:.2f} Close-all-game finishes per Blowout")
    print(f"[{col}] most games in doubt: {doubt.idxmax()} ({doubt.max():.1%})")
    print(f"[{col}] biggest change in any shape's share, first five seasons -> last five: "
          f"{100 * move.max():.1f} points ({move.idxmax()})")
    print(f"[{col}] chi-square test, does the mix of shapes differ between seasons: "
          f"p = {chi2_contingency(pd.crosstab(D.season, D[col])).pvalue:.2f}")
print(f"\npoints per game (both teams): {SHAPE_SEASONS[0]} {ppg[SHAPE_SEASONS[0]]:.1f}, {CUR} {ppg[CUR]:.1f} "
      f"({ppg[CUR] / ppg[SHAPE_SEASONS[0]] - 1:+.0%})")
