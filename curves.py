"""Point-differential curves and per-game metrics from data/nba.db (filled by download.py).

Both outputs have one row per (game, team perspective), indexed by
(game_id, team, opp, is_home, won). Margin is always `team` minus `opp`.

    games, scores = load("2025-26")
    G = grid(games, scores)            # columns = minutes 0..48 (step_min=12 for quarters)
    M = game_metrics(games, scores)

`uv run curves.py` runs the self-check.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).parent / "data" / "nba.db"
REG = 48 * 60  # regulation length in seconds; OT games are tied here by definition
SHAPE_SEASONS = [f"{y}-{(y + 1) % 100:02d}" for y in range(1996, 2026)]  # frozen: 1996-97 .. 2025-26
SHAPES_CSV = Path(__file__).parent / "shapes.csv"


def load(season="2025-26", season_type="Regular Season", db=DB):
    con = sqlite3.connect(db)
    q = "FROM games WHERE season=? AND season_type=?"
    games = pd.read_sql(f"SELECT * {q} ORDER BY game_id", con, params=(season, season_type))
    scores = pd.read_sql(  # rowid = play-by-play order, keeps and-1 free throws after their basket
        f"SELECT * FROM scores WHERE game_id IN (SELECT game_id {q}) ORDER BY game_id, rowid",
        con, params=(season, season_type))
    return games, scores


def _index(games, home_side):
    t, o = ("home", "away") if home_side else ("away", "home")
    won = (games.home_pts > games.away_pts) == home_side
    return pd.MultiIndex.from_arrays(
        [games.game_id, games[t], games[o], np.full(len(games), home_side), won],
        names=["game_id", "team", "opp", "is_home", "won"])


def _both_sides(games, home_vals, away_vals, columns):
    return pd.concat([pd.DataFrame(home_vals, _index(games, True), columns),
                      pd.DataFrame(away_vals, _index(games, False), columns)]).sort_index()


def _plays(games, scores):
    """Per game (in `games` order): elapsed seconds and home margin, with a 0-0 start at t=0."""
    by = dict(list(scores.groupby("game_id", sort=False)))
    for gid in games.game_id:
        s = by[gid]
        yield np.r_[0.0, s.elapsed_sec], np.r_[0, s.home_score - s.away_score]


def grid(games, scores, step_min=1):
    """Margin as of each `step_min` minute of regulation (the score after every play at or before it)."""
    minutes = np.arange(0, 49, step_min)
    home = np.array([m[np.searchsorted(t, minutes * 60, side="right") - 1] for t, m in _plays(games, scores)])
    return _both_sides(games, home, -home, minutes)


def shape_centers(k=6):
    """The k game shapes: average winner's margin at minutes 0..48, smallest average lead first.

    Fit once by k-means on every game of SHAPE_SEASONS and saved to shapes.csv, so adding seasons
    never moves the shapes. Delete shapes.csv to refit.
    """
    if not SHAPES_CSV.exists():
        from sklearn.cluster import KMeans
        X = []
        for s in SHAPE_SEASONS:
            games, scores = load(s)
            assert len(games) > 700, f"{s} has {len(games)} games; finish download.py before fitting shapes"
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
    lead_for_good_sec: when the winner took the lead it never gave back (NaN for the loser).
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
    home = np.c_[mean, std, lead_h, -mn.clip(max=0), mx.clip(min=0), fin, lc, good_h]
    away = np.c_[-mean, std, lead_a, mx.clip(min=0), -mn.clip(max=0), -fin, lc, good_a]
    return _both_sides(games, home, away, cols)


if __name__ == "__main__":
    from download import elapsed_sec, scoring_rows

    # Old seasons write 0-0 on non-scoring rows; recent ones leave them blank. Both must give the same plays.
    clock = ["PT12M00.00S", "PT11M39.00S", "PT11M39.00S", "PT11M39.00S", "PT11M06.00S"]
    for blank in ("0", ""):
        p = pd.DataFrame(dict(period=1, clock=clock, scoreHome=["0", "0", blank, "0", "2"],
                              scoreAway=["0", "2", blank, "3", "3"]))
        s = scoring_rows(p, "g", "HOM", "AWY")
        assert list(zip(s.home_score, s.away_score)) == [(0, 2), (0, 3), (2, 3)], s
        assert list(s.team) == ["AWY", "AWY", "HOM"]

    assert elapsed_sec(1, "PT12M00.00S") == 0
    assert elapsed_sec(2, "PT00M00.00S") == 1440
    assert elapsed_sec(4, "PT00M00.00S") == REG
    assert elapsed_sec(5, "PT02M30.00S") == 3030
    assert elapsed_sec(6, "PT00M00.00S") == 3480

    # HOM leads 2-0 at 1:00, AWY hits a 3 at the half buzzer, HOM ties at the final
    # buzzer (OT), wins 5-3 with a basket 2:30 into OT.
    games = pd.DataFrame([dict(game_id="g1", home="HOM", away="AWY", home_pts=5, away_pts=3)])
    scores = pd.DataFrame(dict(game_id="g1", elapsed_sec=[60, 1440, 2880, 3030],
                               home_score=[2, 2, 3, 5], away_score=[0, 3, 3, 3]))
    G = grid(games, scores)
    h, a = G.xs("HOM", level="team").iloc[0], G.xs("AWY", level="team").iloc[0]
    assert (h[0], h[1], h[23], h[24], h[47], h[48]) == (0, 2, 2, -1, -1, 0), h
    assert (a == -h).all()
    assert list(grid(games, scores, step_min=12).columns) == [0, 12, 24, 36, 48]
    assert G.index.get_level_values("won").tolist() == [False, True]  # sorted: AWY row first

    M = game_metrics(games, scores)
    hm, am = M.xs("HOM", level="team").iloc[0], M.xs("AWY", level="team").iloc[0]
    assert np.isclose(hm.mean_margin, (2 * 1380 - 1 * 1440) / REG) and np.isclose(am.mean_margin, -hm.mean_margin)
    assert np.isclose(hm.pct_leading, 1380 / REG) and np.isclose(am.pct_leading, 1440 / REG)
    assert (hm.max_deficit, hm.max_lead, am.max_deficit, am.max_lead) == (1, 2, 2, 1)
    assert (hm.final_margin, am.final_margin, hm.lead_changes) == (2, -2, 2)
    assert hm.lead_for_good_sec == 3030 and np.isnan(am.lead_for_good_sec)

    assert list(nearest_shape(np.array([[0, 1], [9, 8.], [5, 6]]), np.array([[0, 0], [10, 10.]]))) == [0, 1, 1]
    assert SHAPE_SEASONS[0] == "1996-97" and SHAPE_SEASONS[-1] == "2025-26" and len(SHAPE_SEASONS) == 30
    print("curves.py self-check passed")
