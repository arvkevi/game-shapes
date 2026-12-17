"""NFL data for the blog post's interactive charts -> arvkevi.github.io/src/data/nfl-shapes/*.json.

The NFL twin of the root export_blog_data.py (kept separate: imports only from nfl/).
Run from the project root: `uv run nfl/export_blog_data.py`.
"""
import json
from pathlib import Path

import numpy as np

from curves import SHAPE_SEASONS, grid, load, nearest_shape, shape_centers
from plotstyle import SHAPES

OUT = Path(__file__).parent.parent.parent / "arvkevi.github.io" / "src" / "data" / "nfl-shapes"
NAMES = ["Comeback", "Close all game", "Second-half pull-away", "Early lead, held", "Steady runaway", "Blowout"]


def winners(seasons=SHAPE_SEASONS):
    """season -> (points per game, both teams; the winner's curve of every decided game)."""
    out = {}
    for s in seasons:
        g, sc = load(s)
        out[s] = ((g.home_pts + g.away_pts).mean(), grid(g, sc).xs(True, level="won").to_numpy(float))
    return out


def shapes_by_k(W, ks=range(4, 9)):
    """k-means at k = 4..8 on every decided game (same fits as across_seasons' shapes_by_k figure).
    Each center is tagged with the one of the six it most resembles and its share of games."""
    from sklearn.cluster import KMeans
    X = np.vstack([w for _, w in W.values()])
    S = shape_centers(len(NAMES)).to_numpy()
    out = {"games": len(X), "seasons": [SHAPE_SEASONS[0], SHAPE_SEASONS[-1]],
           "six": [{"name": n, "color": c, "center": S[i].round(1).tolist()} for i, (n, c) in enumerate(zip(NAMES, SHAPES))],
           "k": {}}
    for k in ks:
        C = S if k == len(NAMES) else KMeans(k, n_init=20, random_state=0).fit(X).cluster_centers_
        share = np.bincount(nearest_shape(X, C), minlength=k) / len(X)
        out["k"][k] = [{"near": int(j), "share": round(float(p), 4), "center": c.round(1).tolist()}
                       for c, j, p in zip(C, nearest_shape(C, S), share)]
    return out


def shape_mix_by_season(W):
    """Share of decided games in each shape, every season: raw, and with margins scaled to the last season's
    scoring (each margin x last season's points per game / this season's, as in across_seasons)."""
    S = shape_centers(len(NAMES)).to_numpy()
    ref = W[SHAPE_SEASONS[-1]][0]
    mix = lambda X: (np.bincount(nearest_shape(X, S), minlength=len(NAMES)) / len(X)).round(4).tolist()
    return {"shapes": [{"name": n, "color": c} for n, c in zip(NAMES, SHAPES)],
            "seasons": [{"season": s, "ppg": round(float(p), 1), "games": len(X), "raw": mix(X), "adj": mix(X * ref / p)}
                        for s, (p, X) in W.items()]}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    W = winners()
    ladder = shapes_by_k(W)
    (OUT / "shapes_by_k.json").write_text(json.dumps(ladder, separators=(",", ":")))
    mix = shape_mix_by_season(W)
    (OUT / "shape_mix_by_season.json").write_text(json.dumps(mix, separators=(",", ":")))
    print(ladder["games"], "decided games;", {k: [r["share"] for r in v] for k, v in ladder["k"].items()})
    for d in (mix["seasons"][0], mix["seasons"][-1]):
        print(d)
