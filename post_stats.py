"""Every NBA number quoted in the blog post "How Did the Game Go?", in the order the post uses them.

    uv run post_stats.py          # about a minute; needs data/nba.db for 1996-97..2026-27 (see download.py)

The NFL numbers are in nfl/post_stats.py. "Scaled" means each season's margins are multiplied by
(2025-26 points per game / that season's), then the game is sorted into the six frozen shapes again.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from curves import SHAPE_SEASONS, grid, load, nearest_shape, shape_centers

NAMES = ["Comeback", "Close all game", "Second-half pull-away", "Early lead, held", "Steady runaway", "Blowout"]
COMEBACK, CLOSE, PULL, EARLY, RUNAWAY, BLOWOUT = range(6)
CUR = SHAPE_SEASONS[-1]
NOW = "2026-27"  # the season in progress: compared, never part of the shapes
S = shape_centers(len(NAMES)).to_numpy()


def h(title):
    print(f"\n## {title}")


# Every season once: games, the margin grid (both sides), points per game, and one row per game (winner's side).
data = {s: (lambda g, sc: (g, sc, grid(g, sc)))(*load(s)) for s in SHAPE_SEASONS}
ppg = {s: (g.home_pts + g.away_pts).mean() for s, (g, _, _) in data.items()}
rows = []
for s, (g, _, G) in data.items():
    W = G.xs(True, level="won")
    X = W.to_numpy(float)
    rows.append(pd.DataFrame({"season": s, "game_id": W.index.get_level_values("game_id"),
                              "w": W.index.get_level_values("team"), "l": W.index.get_level_values("opp"),
                              "raw": nearest_shape(X, S), "adj": nearest_shape(X * ppg[CUR] / ppg[s], S)}))
D = pd.concat(rows, ignore_index=True)
g, sc, G = data[CUR]

h("Intro")
print(f"{len(D):,} regular-season games, {SHAPE_SEASONS[0]} to {CUR}; {len(g):,} in {CUR}")

h("Two 8-point wins")
side = pd.concat([pd.DataFrame({"game_id": g.game_id, "team": g.home, "opp": g.away, "m": g.home_pts - g.away_pts,
                                "pts": g.home_pts.astype(str) + "–" + g.away_pts.astype(str), "date": g.game_date}),
                  pd.DataFrame({"game_id": g.game_id, "team": g.away, "opp": g.home, "m": g.away_pts - g.home_pts,
                                "pts": g.away_pts.astype(str) + "–" + g.home_pts.astype(str), "date": g.game_date})])
bos = side[(side.team == "BOS") & (side.m == 8) & side.opp.isin(["IND", "POR"])]
for r in bos.itertuples():
    c = G.xs((r.game_id, "BOS"), level=("game_id", "team")).iloc[0].to_numpy()
    s = sc[sc.game_id == r.game_id]
    home = g.set_index("game_id").home[r.game_id] == "BOS"
    worst = ((s.home_score - s.away_score) * (1 if home else -1)).min()
    shape = NAMES[D.set_index("game_id").raw[r.game_id]]
    print(f"BOS {r.pts} {r.opp}, {r.date}: after Q1 {c[12]:+.0f}, half {c[24]:+.0f}; "
          f"{'never trailed' if worst >= 0 else f'trailed by as many as {-worst}'}; shape: {shape}")
W = G.xs(True, level="won")
W = W[W[48] != 0]  # decided in regulation
pairs = []
for (team, m), grp in W.groupby([W.index.get_level_values("team"), W[48]]):
    A, opp = grp.to_numpy(float), grp.index.get_level_values("opp")
    pairs += [(np.sqrt(((A[i] - A[j]) ** 2).mean()), team, int(m), opp[i], opp[j])
              for i in range(len(A)) for j in range(i + 1, len(A))]
top = max(pairs)
print(f"{len(pairs)} pairs of wins by the same team with the same final margin; most different: "
      f"{top[1]} +{top[2]} vs {top[3]} and {top[4]}, root-mean-square gap {top[0]:.1f} points")

h("A season of lines")
mean = G.groupby(level="team").mean()
rec = side.groupby("team").m.agg(w=lambda m: (m > 0).sum(), l=lambda m: (m < 0).sum(), diff="mean")
close = side[side.m.abs() <= 5].groupby("team").m.agg(w=lambda m: int((m > 0).sum()), l=lambda m: int((m < 0).sum()))
print(f"MIA average margin after Q1 {mean.loc['MIA', 12]:+.1f}, over the last three quarters {mean.loc['MIA', 48] - mean.loc['MIA', 12]:+.1f}")
print(f"CLE average margin at the half {mean.loc['CLE', 24]:+.1f}, in the second half {mean.loc['CLE', 48] - mean.loc['CLE', 24]:+.1f}")
for t in ("NYK", "LAL", "CHA"):
    r = rec.loc[t]
    print(f"{t} {r.w:.0f}–{r.l:.0f}, outscored opponents by {r['diff']:.1f} a game; "
          f"in games decided by 5 or fewer: {close.loc[t, 'w']}–{close.loc[t, 'l']}")

h("Six ways an NBA game unfolds")
share = np.bincount(D.raw, minlength=6) / len(D)
print("share of all games: " + ", ".join(f"{n} {p:.1%}" for n, p in zip(NAMES, share)))
# Back-to-backs: games where exactly one team played the night before, vs games where neither did (same season).
T = pd.concat([pd.DataFrame({"season": s, "game_id": gg.game_id, "team": gg[a], "date": pd.to_datetime(gg.game_date)})
               for s, (gg, _, _) in data.items() for a in ("home", "away")]).sort_values(["season", "team", "date"])
T["b2b"] = T.groupby(["season", "team"]).date.diff().dt.days.eq(1)
B = D.set_index("game_id").join(T.groupby("game_id").b2b.sum().rename("tired"))
one, rested = B[B.tired == 1], B[B.tired == 0]
p = (rested.raw == PULL).groupby(rested.season).mean()   # pull-away share when both teams are rested, by season
n = one.groupby("season").size()
exp, var = (n * p).sum(), (n * p * (1 - p)).sum()
obs = (one.raw == PULL).sum()
print(f"Second-half pull-aways: {obs / len(one):.1%} of {len(one):,} games with one team on the second night of a "
      f"back-to-back; expected {exp / len(one):.1%} from {len(rested):,} games with both rested (season-matched), "
      f"z = {(obs - exp) / np.sqrt(var):.1f}")

h("How each team won, and how it lost")
for col in ("raw", "adj"):
    wins = pd.crosstab([D.season, D.w], D[col]).reindex(columns=range(6), fill_value=0)
    losses = pd.crosstab([D.season, D.l], D[col]).reindex(columns=range(6), fill_value=0).reindex(wins.index, fill_value=0)
    if col == "raw":
        nW, nL = wins.sum(axis=1), losses.sum(axis=1)
        pct = nW / (nW + nL)
    top = lambda c: ", ".join(f"{t} {s}" for s, t in c.index)
    b = wins[BLOWOUT]
    print(f"[{col}] OKC Blowout wins {b[(CUR, 'OKC')]}; team-seasons with more: {(b > b[(CUR, 'OKC')]).sum()}; "
          f"with as many: {top(b[b == b[(CUR, 'OKC')]])}")
    cb = wins[COMEBACK][pct >= 0.5]
    print(f"[{col}] MIA Comeback wins {cb[(CUR, 'MIA')]} of {nW[(CUR, 'MIA')]}; fewest of any .500-or-better "
          f"team-season: {cb.min()} ({top(cb[cb == cb.min()])})")
    r = losses[RUNAWAY]
    print(f"[{col}] IND Steady-runaway losses {r[(CUR, 'IND')]}; next most: {r.drop((CUR, 'IND')).max()} "
          f"({top(r.drop((CUR, 'IND')).nlargest(1))})")
tor = D[(D.season == CUR) & (D.l == "TOR")]
print(f"TOR lost {len(tor)}; {(tor.raw == PULL).sum()} were Second-half pull-aways ({(tor.raw == PULL).mean():.0%}), "
      f"against {(D[D.season == CUR].raw == PULL).mean():.0%} of all {CUR} games")

h("The most lopsided NBA season")
mix = {col: pd.DataFrame({s: np.bincount(d[col], minlength=6) / len(d) for s, d in D.groupby("season")}, index=NAMES).T
       for col in ("raw", "adj")}
for col, M in mix.items():
    doubt, lop = M[NAMES[COMEBACK]] + M[NAMES[CLOSE]], M[NAMES[RUNAWAY]] + M[NAMES[BLOWOUT]]
    print(f"[{col}] {CUR}: in doubt (Comeback or Close all game) {doubt[CUR]:.1%}, rank {int(doubt.rank()[CUR])} "
          f"from the fewest of {len(M)}; Steady runaway or Blowout {lop[CUR]:.1%}, rank "
          f"{int(lop.rank(ascending=False)[CUR])} from the most")
    print(f"[{col}] first five seasons -> last five: Blowouts {M.Blowout.iloc[:5].mean():.1%} -> "
          f"{M.Blowout.iloc[-5:].mean():.1%}; Steady runaway or Blowout {lop.iloc[:5].mean():.1%} -> {lop.iloc[-5:].mean():.1%}")
print(f"points per game (both teams): {SHAPE_SEASONS[0]} {ppg[SHAPE_SEASONS[0]]:.1f}, {CUR} {ppg[CUR]:.1f}")

h(f"{NOW} so far (the last column of the season-by-season chart)")
gn, scn = load(NOW)
N = len(gn)
X = grid(gn, scn).xs(True, level="won").to_numpy(float)
ppg_now = (gn.home_pts + gn.away_pts).mean()
now = pd.DataFrame({"raw": nearest_shape(X, S), "adj": nearest_shape(X * ppg[CUR] / ppg_now, S)})  # as D's adj
first = {s: set(gg.sort_values(["game_date", "game_id"]).game_id.head(N)) for s, (gg, _, _) in data.items()}
E = D.assign(early=[gid in first[s] for s, gid in zip(D.season, D.game_id)])  # each season's first N games by date
print(f"{N} games, {gn.game_date.min()} to {gn.game_date.max()}; points per game so far {ppg_now:.1f}")
for col in ("raw", "adj"):
    lop = E[col].isin([RUNAWAY, BLOWOUT])
    c = E[E.season == CUR]
    print(f"[{col}] Steady runaway or Blowout (Blowout): {NOW} so far {now[col].isin([RUNAWAY, BLOWOUT]).mean():.1%} "
          f"({(now[col] == BLOWOUT).mean():.1%}); {CUR} all {len(c)} games {lop[c.index].mean():.1%} "
          f"({(c[col] == BLOWOUT).mean():.1%}), its first {N} {lop[c.index[c.early]].mean():.1%} "
          f"({(c[col][c.early] == BLOWOUT).mean():.1%}), the other {(~c.early).sum()} {lop[c.index[~c.early]].mean():.1%} "
          f"({(c[col][~c.early] == BLOWOUT).mean():.1%})")
    both = pd.concat([now[col], c[col][c.early]], keys=[NOW, CUR]).reset_index(level=0)
    print(f"[{col}] chi-square, {NOW} so far against {CUR}'s first {N}: "
          f"p = {chi2_contingency(pd.crosstab(both.level_0, both[col])).pvalue:.2g}")
    share = lop.groupby([E.season, E.early]).mean().unstack()
    gap = share[False] - share[True]  # rest of the season minus its first N games
    print(f"[{col}] {CUR}'s rise in Steady runaway or Blowout after its first {N} games: {gap[CUR]:+.1%}, rank "
          f"{int(gap.rank(ascending=False)[CUR])} of {len(gap)} seasons; average season {gap.mean():+.1%}; "
          f"next biggest {gap.drop(CUR).max():+.1%} ({gap.drop(CUR).idxmax()})")

h("NFL comparison (the NBA side; the NFL side is nfl/post_stats.py)")
M = mix["raw"]
print(f"{CUR}: {M.loc[CUR, NAMES[CLOSE]] / M.loc[CUR, NAMES[BLOWOUT]]:.2f} Close-all-game finishes per Blowout")
print(f"Blowouts gained {100 * (M.Blowout.iloc[-5:].mean() - M.Blowout.iloc[:5].mean()):.1f} points of share, "
      f"first five seasons -> last five (raw)")
print(f"scoring rose {ppg[CUR] / ppg[SHAPE_SEASONS[0]] - 1:.0%}, {SHAPE_SEASONS[0]} -> {CUR}")
for col in ("raw", "adj"):
    counts = pd.crosstab(D.season, D[col])
    print(f"[{col}] chi-square test, does the mix of shapes differ between seasons: p = {chi2_contingency(counts).pvalue:.2g}")
    print(f"[{col}] {CUR} against the other seasons pooled: "
          f"p = {chi2_contingency([counts.loc[CUR], counts.drop(CUR).sum()]).pvalue:.2g}")
print(f"games a season: {len(D) / len(SHAPE_SEASONS):.0f} on average, {D.season.value_counts().min()} to "
      f"{D.season.value_counts().max()}")
# Is the NFL's "no difference" just its smaller seasons? Cut every NBA season to the NFL's ~256 decided games.
rng = np.random.default_rng(0)
for col in ("raw", "adj"):
    ps = np.array([chi2_contingency(pd.crosstab(sub.season, sub[col])).pvalue for sub in
                   (D.groupby("season", group_keys=False).sample(256, random_state=rng.integers(1 << 31))
                    for _ in range(500))])
    print(f"[{col}] NBA cut to 256 games a season, 500 random draws: seasons differ (p < 0.05) in {(ps < 0.05).mean():.0%}")
