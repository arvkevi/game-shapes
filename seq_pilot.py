"""Pilot: does a game's history predict the next score beyond the scoreboard?

Each scoring event in regulation (who scored, and 1, 2 or 3 points) is predicted from when it happens,
plus what the model may see of the game so far. Three identical transformers differ only in that:
  window 1:   the scoreboard (margin, clock, time since the last score), the last event, team strength
  window 16:  the same plus the 15 events before it
  full:       the whole game so far
The gap between window 1 and full is everything history adds beyond the current state (momentum,
runs, fatigue...). Held-out games (10%, by game id), loss in bits per event. Baselines: class
frequencies, a last-event Markov table, and XGBoost on the window-1 features.

`uv run seq_pilot.py` (about 20 minutes on an M2 Pro). Writes figures/all-seasons/seq_pilot_gain_by_minute.png.
"""
import math
import os
import sqlite3
import time
import zlib
from pathlib import Path

# torch and xgboost each bundle an OpenMP runtime; on macOS loading both segfaults unless OpenMP uses one
# thread. The transformers run on the GPU, so this only slows the XGBoost baseline.
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = Path(__file__).parent
DB = ROOT / "data" / "nba.db"
REG, L, BOS = 2880, 192, 6  # regulation seconds, max events per game, "no previous event" token
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
LN2 = math.log(2)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def load_events():
    con = sqlite3.connect(DB)
    q = "FROM games WHERE season_type='Regular Season' AND season <= '2025-26'"
    g = pd.read_sql(f"SELECT game_id, season, game_date, home, away, home_pts, away_pts {q}", con)
    s = pd.read_sql(f"""SELECT game_id, elapsed_sec t, home_score h, away_score a FROM scores
                        WHERE game_id IN (SELECT game_id {q}) ORDER BY game_id, rowid""", con)
    by = s.groupby("game_id")
    s["dh"], s["da"], s["dt"] = by.h.diff().fillna(s.h), by.a.diff().fillna(s.a), by.t.diff().fillna(s.t)
    pts = np.where(s.dh > 0, s.dh, s.da)
    bad = s.game_id[(pts < 1) | (pts > 3) | ((s.dh > 0) & (s.da > 0))].unique()  # score corrections, merged rows
    s = s[~s.game_id.isin(bad) & (s.t <= REG)].copy()
    s["cls"] = np.where(s.dh > 0, 0, 3) + np.where(s.dh > 0, s.dh, s.da).astype(int) - 1  # home 1/2/3, away 1/2/3
    s["margin"] = (s.h - s.dh) - (s.a - s.da)  # home margin just before the event
    side = pd.concat([g.assign(team=g.home, m=g.home_pts - g.away_pts), g.assign(team=g.away, m=g.away_pts - g.home_pts)])
    strength = side.groupby(["season", "team"]).m.mean()  # season point differential
    g["hs"] = strength.loc[list(zip(g.season, g.home))].to_numpy()
    g["as_"] = strength.loc[list(zip(g.season, g.away))].to_numpy()
    g["yr"] = g.season.str[:4].astype(int)
    s = s.merge(g[["game_id", "hs", "as_", "yr"]], on="game_id")
    assert (s.groupby("game_id").margin.first() == 0).all()  # every game starts 0-0
    return s, g.set_index("game_id"), len(bad)


def tensors(s):
    """Per game, padded to L: previous event, features for the next one, its class, and its minute."""
    gid = s.game_id.to_numpy()
    games, gi = np.unique(gid, return_inverse=True)
    pos = s.groupby("game_id").cumcount().to_numpy()
    keep = pos < L
    gi, pos, s = gi[keep], pos[keep], s[keep]
    n = len(games)
    prev = np.full((n, L), BOS, np.int64)
    y = np.full((n, L), -100, np.int64)
    x = np.zeros((n, L, 7), np.float32)
    minute = np.full((n, L), -1, np.int64)
    cls = s.cls.to_numpy()
    y[gi, pos] = cls
    nxt = pos + 1 < L
    prev[gi[nxt], pos[nxt] + 1] = cls[nxt]
    x[gi, pos] = np.c_[s.margin / 10, s.t / REG, np.log1p(s.dt) / 5, s.dt == 0, s.hs / 10, s.as_ / 10, (s.yr - 2010) / 15]
    minute[gi, pos] = np.minimum(s.t.to_numpy() // 60, 47)
    return games, prev, x, y, minute


class Net(nn.Module):
    def __init__(self, nf=7, d=128, layers=4, heads=4):
        super().__init__()
        self.tok, self.feat, self.pos = nn.Embedding(7, d), nn.Linear(nf, d), nn.Embedding(L, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 6))

    def forward(self, prev, x, mask):
        h = self.tok(prev) + self.feat(x) + self.pos.weight[: prev.shape[1]]
        return self.out(self.enc(h, mask=mask))


def window_mask(w):
    i = torch.arange(L)
    allowed = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < w)  # see yourself and w-1 events back
    return ~allowed


def token_nll(m, idx, prev, x, y, mask, bs=256):
    """NLL (nats) of every real event in games idx, in row order."""
    m.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), bs):
            i = idx[b:b + bs]
            lp = Fn.log_softmax(m(prev[i], x[i], mask), -1)
            yy = y[i]
            ok = yy >= 0
            out.append(-lp[ok].gather(1, yy[ok][:, None]).squeeze(1).cpu())
    return torch.cat(out).numpy()


def train(w, data, tr, va, epochs=6, bs=128):
    prev, x, y = data
    torch.manual_seed(0)
    m = Net().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.01)
    steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    mask = window_mask(w).to(DEV)
    rng = np.random.default_rng(0)
    best, keep = float("inf"), None
    for ep in range(epochs):
        m.train()
        tr = rng.permutation(tr)
        for b in range(0, len(tr), bs):
            i = torch.from_numpy(tr[b:b + bs]).to(DEV)
            logits = m(prev[i], x[i], mask)
            loss = Fn.cross_entropy(logits.reshape(-1, 6), y[i].reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        v = token_nll(m, va, prev, x, y, mask).mean() / LN2
        log(f"window {w}: epoch {ep + 1}, validation {v:.4f} bits/event")
        if v < best:
            best, keep = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(keep)
    return m, mask


def boot(diff, games, n=500, seed=0):
    """95% interval of a mean per-event difference, resampling games."""
    u, inv = np.unique(games, return_inverse=True)
    sums, cnt = np.bincount(inv, diff), np.bincount(inv)
    rng = np.random.default_rng(seed)
    r = [(sums[j].sum() / cnt[j].sum()) for j in (rng.integers(0, len(u), len(u)) for _ in range(n))]
    return np.percentile(r, [2.5, 97.5])


if __name__ == "__main__":
    s, G, nbad = load_events()
    games, prev, x, y, minute = tensors(s)
    split = np.array([zlib.crc32(g.encode()) % 10 for g in games])
    tr, va, te = (np.flatnonzero(split >= 2), np.flatnonzero(split == 1), np.flatnonzero(split == 0))
    log(f"{len(games)} games ({nbad} left out for score glitches), {int((y >= 0).sum())} events; "
        f"train {len(tr)}, validation {len(va)}, test {len(te)} games; device {DEV}")
    P, X, Y = (torch.from_numpy(a).to(DEV) for a in (prev, x, y))
    ok = y >= 0

    def rows(idx):  # flattened real events of games idx, same order as token_nll
        sel = np.zeros_like(ok)
        sel[idx] = ok[idx]
        return sel

    te_rows, tr_rows = rows(te), rows(tr)
    yt, pt, dt0 = y[te_rows], prev[te_rows], x[te_rows][:, 3] > 0
    res = {}

    # Baselines
    freq = np.bincount(y[tr_rows], minlength=6) + 1
    res["class frequencies"] = -np.log(freq / freq.sum())[yt]
    cnt = np.ones((7, 2, 6))
    np.add.at(cnt, (prev[tr_rows], (x[tr_rows][:, 3] > 0).astype(int), y[tr_rows]), 1)
    res["last event (Markov)"] = -np.log((cnt / cnt.sum(-1, keepdims=True))[pt, dt0.astype(int), yt])
    import xgboost as xgb
    feats = lambda r: np.c_[np.eye(7)[prev[r]], x[r]]
    sub = np.flatnonzero(tr_rows.ravel())
    sub = np.random.default_rng(0).choice(sub, min(len(sub), 800_000), replace=False)
    flat_y, flat_x, flat_p = y.ravel(), x.reshape(-1, 7), prev.ravel()
    va_r = np.flatnonzero(rows(va).ravel())
    bst = xgb.train({"objective": "multi:softprob", "num_class": 6, "max_depth": 8, "eta": 0.1, "tree_method": "hist",
                     "eval_metric": "mlogloss"},
                    xgb.DMatrix(np.c_[np.eye(7)[flat_p[sub]], flat_x[sub]], flat_y[sub]), 400,
                    evals=[(xgb.DMatrix(np.c_[np.eye(7)[flat_p[va_r]], flat_x[va_r]], flat_y[va_r]), "val")],
                    early_stopping_rounds=20, verbose_eval=False)
    pr = bst.predict(xgb.DMatrix(feats(te_rows)), iteration_range=(0, bst.best_iteration + 1))
    res["XGBoost, scoreboard + last event"] = -np.log(pr[np.arange(len(yt)), yt])
    log("baselines done")

    for w, name in [(1, "transformer, window 1 (scoreboard + last event)"), (16, "transformer, last 16 events"),
                    (L, "transformer, whole game so far")]:
        m, mask = train(w, (P, X, Y), tr, va)
        res[name] = token_nll(m, te, P, X, Y, mask)

    g_of = np.broadcast_to(np.arange(len(games))[:, None], y.shape)[te_rows]
    mins = minute[te_rows]
    print("\nHeld-out bits per event (lower is better):")
    for k, v in res.items():
        print(f"  {k:52s} {v.mean() / LN2:.4f}")
    w1, w16, full = (res[k] / LN2 for k in list(res)[3:6])
    for a, b, label in [(w1, full, "whole game vs scoreboard"), (w16, full, "whole game vs last 16 events")]:
        d = a - b
        lo, hi = boot(d, g_of)
        late = mins >= 45
        print(f"  gain, {label}: {d.mean():+.4f} bits/event (95% {lo:+.4f} to {hi:+.4f}); "
              f"minutes 0-44 {d[~late].mean():+.4f}, last 3 minutes {d[late].mean():+.4f}")

    # Most and least surprising held-out games under the full model
    per = pd.DataFrame({"g": g_of, "nll": full}).groupby("g").nll.agg(["mean", "size"])
    per = per[per["size"] >= 80]
    for title, pick in [("most surprising", per.nlargest(5, "mean")), ("most predictable", per.nsmallest(3, "mean"))]:
        print(f"\n{title} held-out games (bits per event):")
        for gi_, r in pick.iterrows():
            row = G.loc[games[gi_]]
            print(f"  {row.game_date} {row.away} {row.away_pts} at {row.home} {row.home_pts}: {r['mean']:.3f} ({int(r['size'])} events)")

    # Figure: what history adds, minute by minute
    import matplotlib.pyplot as plt
    import plotstyle as ps
    ps.use("all-seasons")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ps.minute_axis(ax)
    ax.axhline(0, color=ps.INK, lw=0.7)
    for a, label, c in [(w1, "vs. scoreboard + last event", ps.ACCENT), (w16, "vs. last 16 events", ps.MUTED)]:
        d = a - full
        mu = np.array([d[mins == k].mean() for k in range(48)])
        ci = np.array([boot(d[mins == k], g_of[mins == k], n=200) for k in range(48)])
        ax.fill_between(np.arange(48) + 0.5, ci[:, 0], ci[:, 1], color=c, alpha=0.18, lw=0)
        ax.plot(np.arange(48) + 0.5, mu, color=c, lw=2, label=label)
    ax.set_xlabel("Minute of regulation")
    ax.set_ylabel("Bits saved per event by seeing the whole game")
    ax.legend(frameon=False, loc="upper left")
    ps.frame(fig, "What a game's history adds to predicting the next score",
             "Held-out NBA games, 1996-97 to 2025-26. Above zero: the whole game so far predicts the next score better. "
             "Band: 95% interval over games.",
             source="Source: NBA play-by-play via nba_api · regular seasons 1996-97 to 2025-26")
    ps.save(fig, "seq_pilot_gain_by_minute")
    log("done")
