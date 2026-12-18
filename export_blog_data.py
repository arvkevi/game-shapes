"""Write the blog's chart data (JSON) into the site repo: `uv run export_blog_data.py`.

Numbers come from curves.py, so they match the notebooks.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.static import teams

from curves import SHAPE_SEASONS, grid, load, nearest_shape, shape_centers
from plotstyle import SHAPES, TEAM

OUT = Path(__file__).parent.parent / "arvkevi.github.io" / "src" / "data" / "nba-shapes"
NAMES = ["Comeback", "Close all game", "Second-half pull-away", "Early lead, held", "Steady runaway", "Blowout"]
MINUTES = np.arange(49)
NOW = "2026-27"  # the season in progress: compared, never part of the shapes

# The pair 02_game_shapes finds: of all 2025-26 same-margin wins by one team, the two that differ most.
PAIR = ["0022500403", "0022500660"]  # BOS vs IND (Dec 22, 2025), BOS vs POR (Jan 26, 2026)


def same_margin_two_games():
    games, scores = load("2025-26")
    games = games[games.game_id.isin(PAIR)]
    W = grid(games, scores[scores.game_id.isin(PAIR)]).xs(True, level="won")
    shape = nearest_shape(W.to_numpy(float), shape_centers(len(NAMES)).to_numpy())
    out = []
    for (gid, team, opp, home), margin, c in zip(W.index, W.to_numpy(), shape):
        g, s = games.set_index("game_id").loc[gid], scores[scores.game_id == gid]
        i = np.searchsorted(np.r_[0, s.elapsed_sec], MINUTES * 60, side="right") - 1  # same rule as grid()
        pts = np.c_[np.r_[0, s.home_score][i], np.r_[0, s.away_score][i]][:, ::1 if home else -1]
        assert (pts[:, 0] - pts[:, 1] == margin).all()
        out.append({"id": gid, "date": g.game_date, "team": team, "opp": opp,
                    "opp_city": teams.find_team_by_abbreviation(opp)["city"], "home": bool(home),
                    "final": [int(g.home_pts), int(g.away_pts)][::1 if home else -1],
                    "shape": NAMES[c], "color": SHAPES[c], "score": pts.tolist()})
    out.sort(key=lambda d: np.mean([a - b for a, b in d["score"]]))  # the one that trailed first
    assert len({d["final"][0] - d["final"][1] for d in out}) == 1  # same final margin
    return out


def season_lines(season="2025-26"):
    """Every game once (home margin by minute) plus each team's record, point differential, and
    average and standard deviation of its margin at each minute (as in 01_team_seasons)."""
    games, scores = load(season)
    G = grid(games, scores)
    by = G.groupby(level="team")
    diff = pd.concat([games.set_index("home").home_pts - games.set_index("home").away_pts,
                      games.set_index("away").away_pts - games.set_index("away").home_pts]).groupby(level=0)
    teams = [{"team": t, "w": int(diff.get_group(t).gt(0).sum()), "l": int(diff.get_group(t).lt(0).sum()),
              "diff": round(float(diff.get_group(t).mean()), 2), "color": TEAM[t],
              "mean": by.mean().loc[t].round(1).tolist(), "sd": by.std().loc[t].round(1).tolist()}
             for t in by.groups]
    teams.sort(key=lambda d: -d["diff"])  # panels sorted by point differential
    home = G.xs(True, level="is_home")
    S = shape_centers(len(NAMES))
    W = G.xs(True, level="won")  # winner's curve, one per game
    shape = dict(zip(W.index.get_level_values("game_id"), nearest_shape(W.to_numpy(float), S.to_numpy())))
    return {"season": season, "teams": teams,
            "shapes": [{"name": n, "color": c, "center": S.iloc[i].round(1).tolist()}
                       for i, (n, c) in enumerate(zip(NAMES, SHAPES))],
            "games": [{"id": gid, "date": d, "home": h, "away": a, "hp": int(hp), "ap": int(ap),
                       "s": int(shape[gid]), "m": home.xs(gid, level="game_id").iloc[0].astype(int).tolist()}
                      for gid, d, h, a, hp, ap in games[["game_id", "game_date", "home", "away", "home_pts", "away_pts"]]
                      .itertuples(index=False)]}


def shapes_by_k(ks=range(4, 9)):
    """k-means at k = 4..8 on every game of SHAPE_SEASONS (same fits as across_seasons' shapes_by_k figure).
    Each center is tagged with the one of the six it most resembles and its share of games."""
    from sklearn.cluster import KMeans
    X = np.vstack([grid(*load(s)).xs(True, level="won").to_numpy(float) for s in SHAPE_SEASONS])
    S = shape_centers(len(NAMES)).to_numpy()
    out = {"games": len(X), "seasons": [SHAPE_SEASONS[0], SHAPE_SEASONS[-1]],
           "six": [{"name": n, "color": c, "center": S[i].round(1).tolist()} for i, (n, c) in enumerate(zip(NAMES, SHAPES))],
           "k": {}}
    for k in ks:
        C = S if k == len(NAMES) else KMeans(k, n_init=20, random_state=0).fit(X).cluster_centers_
        share = np.bincount(nearest_shape(X, C), minlength=k) / len(X)
        out.setdefault("sse", {})[k] = round(float(((X[:, None] - C[None]) ** 2).sum(-1).min(1).sum()))  # k-means inertia
        out["k"][k] = [{"near": int(j), "share": round(float(p), 4), "center": c.round(1).tolist()}
                       for c, j, p in zip(C, nearest_shape(C, S), share)]
    return out


def shape_mix_by_season():
    """Share of games in each shape, every season: raw, and with margins scaled to 2025-26 scoring
    (each margin x 2025-26 points per game / this season's, as in across_seasons).
    NOW, the season in progress, comes last, marked partial: its games so far, scaled by its points per game so far."""
    S = shape_centers(len(NAMES)).to_numpy()
    rows = []
    for s in SHAPE_SEASONS + [NOW]:
        g, sc = load(s)
        rows.append((s, (g.home_pts + g.away_pts).mean(), grid(g, sc).xs(True, level="won").to_numpy(float)))
    ref = rows[len(SHAPE_SEASONS) - 1][1]
    mix = lambda X: (np.bincount(nearest_shape(X, S), minlength=len(NAMES)) / len(X)).round(4).tolist()
    return {"shapes": [{"name": n, "color": c} for n, c in zip(NAMES, SHAPES)],
            "seasons": [{"season": s, "ppg": round(float(p), 1), "games": len(X), "raw": mix(X), "adj": mix(X * ref / p)}
                        | ({"partial": True} if s == NOW else {}) for s, p, X in rows]}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = same_margin_two_games()
    (OUT / "same_margin_two_games.json").write_text(json.dumps(data, separators=(",", ":")))
    lines = season_lines()
    (OUT / "season_2025_26.json").write_text(json.dumps(lines, separators=(",", ":")))
    mix = shape_mix_by_season()
    (OUT / "shape_mix_by_season.json").write_text(json.dumps(mix, separators=(",", ":")))
    for d in (mix["seasons"][0], *mix["seasons"][-2:]):
        print(d["season"], d["ppg"], "raw", d["raw"], "adj", d["adj"])
    ladder = shapes_by_k()
    (OUT / "shapes_by_k.json").write_text(json.dumps(ladder, separators=(",", ":")))
    for k, cs in ladder["k"].items():
        print(k, "shapes:", ", ".join(f'{NAMES[c["near"]]} {c["share"]:.0%}' for c in sorted(cs, key=lambda c: c["near"])))
    print(len(lines["games"]), "games;", " ".join(f'{t["team"]} {t["w"]}-{t["l"]} {t["diff"]:+.1f}' for t in lines["teams"][:4]), "...")
    for d in data:
        m = [a - b for a, b in d["score"]]
        print(d["date"], d["team"], "vs" if d["home"] else "at", d["opp"], d["final"], d["shape"],
              f"Q1 {m[12]:+d}, half {m[24]:+d}, Q3 {m[36]:+d}, low {min(m):+d}, high {max(m):+d}")
