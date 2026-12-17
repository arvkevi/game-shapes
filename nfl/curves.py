"""NFL point-differential curves and per-game metrics from nfl/data/nfl.db (filled by download.py).

Both outputs have one row per (game, team perspective), indexed by
(game_id, team, opp, is_home, won). Margin is always `team` minus `opp`. In a tie neither side has won=True.

    games, scores = load("2025")
    G = grid(games, scores)            # columns = minutes 0..60 (step_min=15 for quarters)
    M = game_metrics(games, scores)

`uv run nfl/curves.py` runs the self-check.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).parent / "data" / "nfl.db"
GAME_MIN = 60
REG = GAME_MIN * 60  # regulation length in seconds; OT games are tied here by definition
SHAPE_SEASONS = [str(y) for y in range(1999, 2026)]  # frozen: 1999 .. 2025, every complete season in nflverse
SHAPES_CSV = Path(__file__).parent / "shapes.csv"


def load(season="2025", season_type="REG", db=DB):
    con = sqlite3.connect(db)
    q = "FROM games WHERE season=? AND season_type=?"
    games = pd.read_sql(f"SELECT * {q} ORDER BY game_id", con, params=(str(season), season_type))
    scores = pd.read_sql(  # rowid = play-by-play order, keeps the extra point after its touchdown
        f"SELECT * FROM scores WHERE game_id IN (SELECT game_id {q}) ORDER BY game_id, rowid",
        con, params=(str(season), season_type))
    return games, scores


def _index(games, home_side):
    t, o = ("home", "away") if home_side else ("away", "home")
    won = (games.home_pts > games.away_pts) if home_side else (games.away_pts > games.home_pts)   # ties: neither
    return pd.MultiIndex.from_arrays(
        [games.game_id, games[t], games[o], np.full(len(games), home_side), won],
        names=["game_id", "team", "opp", "is_home", "won"])


def _both_sides(games, home_vals, away_vals, columns):
    return pd.concat([pd.DataFrame(home_vals, _index(games, True), columns),
                      pd.DataFrame(away_vals, _index(games, False), columns)]).sort_index()


def _plays(games, scores):
    """Per game (in `games` order): elapsed seconds and home margin, with a 0-0 start at t=0."""
    by = dict(list(scores.groupby("game_id", sort=False)))
    none = scores.iloc[:0]
    for gid in games.game_id:
        s = by.get(gid, none)   # a scoreless game has no rows
        yield np.r_[0.0, s.elapsed_sec], np.r_[0, s.home_score - s.away_score]


def grid(games, scores, step_min=1):
    """Margin as of each `step_min` minute of regulation (the score after every play at or before it)."""
    minutes = np.arange(0, GAME_MIN + 1, step_min)
    home = np.array([m[np.searchsorted(t, minutes * 60, side="right") - 1] for t, m in _plays(games, scores)])
    return _both_sides(games, home, -home, minutes)


def shape_centers(k):
    """The k game shapes: average winner's margin at minutes 0..60, smallest average lead first.

    Fit once by k-means on every decided game (ties have no winner's side) of SHAPE_SEASONS and saved to
    shapes.csv, so adding seasons never moves the shapes. Delete shapes.csv to refit.
    """
    if not SHAPES_CSV.exists():
        from sklearn.cluster import KMeans
        X = []
        for s in SHAPE_SEASONS:
            games, scores = load(s)
            assert len(games) > 200, f"{s} has {len(games)} games; finish download.py before fitting shapes"
            X.append(grid(games, scores).xs(True, level="won").to_numpy(float))
        c = KMeans(k, n_init=20, random_state=0).fit(np.vstack(X)).cluster_centers_
        pd.DataFrame(c[np.argsort(c.mean(axis=1))]).round(3).to_csv(SHAPES_CSV, index_label="shape")
    S = pd.read_csv(SHAPES_CSV, index_col="shape")
    assert len(S) == k, f"shapes.csv has {len(S)} shapes, not {k}; delete it to refit"
    return S


def nearest_shape(X, centers):
    """Row index of the closest center (squared distance over all minutes) for each curve in X."""
    return ((X[:, None, :] - centers[None]) ** 2).sum(axis=-1).argmin(axis=1)


def game_metrics(games, scores):
    """mean/std margin and % time leading are time-weighted over regulation; the rest cover the full game.

    max_deficit / max_lead: biggest hole the team was in / biggest lead it held.
    lead_changes: times the leader switched (ties don't count as a change).
    lead_for_good_sec: when the winner took the lead it never gave back (NaN for the loser and in ties).
    """
    rows = []
    for t, m in _plays(games, scores):
        d = np.diff(np.r_[np.minimum(t, REG), REG])  # how long each margin held, within regulation
        mean = (m * d).sum() / REG
        nz = m[m != 0]
        rows.append([mean, np.sqrt((d * (m - mean) ** 2).sum() / REG),
                     d[m > 0].sum() / REG, d[m < 0].sum() / REG, m.min(), m.max(), m[-1],
                     (np.sign(nz[1:]) != np.sign(nz[:-1])).sum(),
                     t[np.flatnonzero(m <= 0)[-1] + 1] if m[-1] > 0 else np.nan,
                     t[np.flatnonzero(m >= 0)[-1] + 1] if m[-1] < 0 else np.nan])
    r = np.array(rows, dtype=float)
    cols = ["mean_margin", "std_margin", "pct_leading", "max_deficit", "max_lead", "final_margin",
            "lead_changes", "lead_for_good_sec"]
    mean, std, lead_h, lead_a, mn, mx, fin, lc, good_h, good_a = r.T
    trail_h = np.abs(mn.clip(max=0))   # abs, not negation: -0.0 would print as "-0"
    home = np.c_[mean, std, lead_h, trail_h, mx.clip(min=0), fin, lc, good_h]
    away = np.c_[-mean, std, lead_a, mx.clip(min=0), trail_h, -fin, lc, good_a]
    return _both_sides(games, home, away, cols)


if __name__ == "__main__":
    import polars as pl
    from download import elapsed_sec, scoring_rows

    assert elapsed_sec(1, 900, "2024") == 0
    assert elapsed_sec(2, 0, "2024") == 1800
    assert elapsed_sec(4, 0, "2024") == REG
    assert elapsed_sec(5, 300, "2024") == 3900          # 10-minute OT since 2017
    assert elapsed_sec(5, 300, "2010") == 4200          # 15-minute OT before

    # A touchdown snapped at 7:54 that ends at 7:47, its extra point and kickoff, then a field goal as Q1 runs out.
    # Out-of-order rows carrying an older score must not show up as scoring: a play that "did not occur" (no clock),
    # a timeout called before the field goal, and a play snapped at 0:10, both listed after the field goal.
    p = pl.DataFrame(dict(play_id=[1, 2, 3, 4, 5, 6, 7, 8, 9], qtr=[1, 1, 1, 1, 1, 1, 1, 1, 2],
                          quarter_seconds_remaining=[900, 474, 467, 467, None, 3, 3, 10, 900],
                          total_home_score=[0, 0, 0, 0, 0, 3, 0, 0, 3], total_away_score=[0, 6, 7, 7, 0, 7, 7, 7, 7],
                          timeout=[0, 0, 0, 0, 0, 0, 1, 0, 0]))
    s = scoring_rows(p, "g", "HOM", "AWY", "2024")
    assert [(r[2], r[3], r[4], r[5], r[6]) for r in s] == [
        ("7:47", 433, 0, 6, "AWY"), ("7:47", 433, 0, 7, "AWY"), ("0:00", 900, 3, 7, "HOM")], s

    # HOM leads 7-0 at 1:00, AWY hits a field goal and a TD by the half, HOM ties at the final gun (OT),
    # wins 13-10 with a TD 2:30 into OT; plus a 3-3 tie between two other teams.
    games = pd.DataFrame([dict(game_id="g1", home="HOM", away="AWY", home_pts=13, away_pts=10),
                          dict(game_id="g2", home="TIE", away="TOO", home_pts=3, away_pts=3)])
    scores = pd.DataFrame(dict(game_id=["g1"] * 4 + ["g2"] * 2, elapsed_sec=[60, 1800, 3600, 3750, 100, 200],
                               home_score=[7, 7, 10, 13, 3, 3], away_score=[0, 10, 10, 10, 0, 3]))
    G = grid(games, scores)
    h, a = G.xs("HOM", level="team").iloc[0], G.xs("AWY", level="team").iloc[0]
    assert (h[0], h[1], h[29], h[30], h[59], h[60]) == (0, 7, 7, -3, -3, 0), h
    assert (a == -h).all()
    assert list(grid(games, scores, step_min=15).columns) == [0, 15, 30, 45, 60]
    assert not G.xs("g2", level="game_id").index.get_level_values("won").any()   # a tie has no winner
    assert len(G.xs(True, level="won")) == 1

    M = game_metrics(games, scores)
    hm, am = M.xs("HOM", level="team").iloc[0], M.xs("AWY", level="team").iloc[0]
    assert np.isclose(hm.mean_margin, (7 * 1740 - 3 * 1800) / REG) and np.isclose(am.mean_margin, -hm.mean_margin)
    assert np.isclose(hm.pct_leading, 1740 / REG) and np.isclose(am.pct_leading, 1800 / REG)
    assert (hm.max_deficit, hm.max_lead, am.max_deficit, am.max_lead) == (3, 7, 7, 3)
    assert not np.signbit(M.max_deficit).any() and not np.signbit(M.max_lead).any()   # no -0.0
    assert (hm.final_margin, am.final_margin, hm.lead_changes) == (3, -3, 2)
    assert hm.lead_for_good_sec == 3750 and np.isnan(am.lead_for_good_sec)
    assert np.isnan(M.xs("TIE", level="team").iloc[0].lead_for_good_sec)

    assert list(nearest_shape(np.array([[0, 1], [9, 8.], [5, 6]]), np.array([[0, 0], [10, 10.]]))) == [0, 1, 1]
    assert SHAPE_SEASONS[0] == "1999" and SHAPE_SEASONS[-1] == "2025" and len(SHAPE_SEASONS) == 27
    print("nfl/curves.py self-check passed")
