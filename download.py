"""Re-runnable downloader: every scoring play of every finished NBA game in a season -> data/nba.db.

    uv run download.py --season 2025-26 [--season-type Playoffs] [--limit 3]
    uv run download.py --season 1996-97..2024-25        # a range, newest first

Games already in the database are skipped, so re-running only fetches new games.
"""
import argparse
import sqlite3
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder, playbyplayv3

DB = Path(__file__).parent / "data" / "nba.db"
SCHEMA = """
CREATE TABLE IF NOT EXISTS games(
    game_id TEXT PRIMARY KEY, season TEXT, season_type TEXT, game_date TEXT,
    home TEXT, away TEXT, home_pts INT, away_pts INT, periods INT);
CREATE TABLE IF NOT EXISTS scores(
    game_id TEXT, period INT, clock TEXT, elapsed_sec REAL,
    home_score INT, away_score INT, team TEXT);
CREATE INDEX IF NOT EXISTS scores_game ON scores(game_id);
"""


def elapsed_sec(period, clock):
    """Seconds since tip-off for a 'PT11M36.00S' clock in `period` (12-min quarters, 5-min OTs)."""
    m, s = clock.removeprefix("PT").removesuffix("S").split("M")
    left = int(m) * 60 + float(s)
    if period <= 4:
        return (period - 1) * 720 + 720 - left
    return 2880 + (period - 5) * 300 + 300 - left


def retry(fn, tries=3):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # timeouts, throttling, bad JSON: all worth another try
            if i == tries - 1:
                raise
            print(f"  retry {i + 1} after {type(e).__name__}: {e}")
            time.sleep(5 * 2**i)


def game_list(season, season_type):
    """One row per finished game: game_id, game_date, home, away, home_pts, away_pts."""
    df = retry(lambda: leaguegamefinder.LeagueGameFinder(
        season_nullable=season, season_type_nullable=season_type,
        league_id_nullable="00", timeout=30).get_data_frames()[0])
    df = df[df.WL.notna()]  # unfinished games have no W/L yet
    # "X vs. Y": X is home. "X @ Y": Y is home. Neutral-site games (London, Cup semis) show "@" on
    # both teams' rows, so read home/away from the MATCHUP text, not from which row it is.
    m = df.MATCHUP.str.extract(r"^(\w+) (vs\.|@) (\w+)$")
    df = df.assign(home=m[0].where(m[1] == "vs.", m[2]), away=m[2].where(m[1] == "vs.", m[0]))
    pts = df.set_index(["GAME_ID", "TEAM_ABBREVIATION"]).PTS
    g = df.drop_duplicates("GAME_ID")
    return pd.DataFrame({
        "game_id": g.GAME_ID, "game_date": g.GAME_DATE, "home": g.home, "away": g.away,
        "home_pts": [pts.get((i, t)) for i, t in zip(g.GAME_ID, g.home)],
        "away_pts": [pts.get((i, t)) for i, t in zip(g.GAME_ID, g.away)],
    }).dropna().sort_values("game_id")


def scoring_rows(p, game_id, home, away):
    """Rows of a PlayByPlayV3 frame where the score changed, with seconds since tip-off.

    Non-scoring rows carry no score: blank in recent seasons, a literal 0-0 in old ones (1990s). A real 0-0 only
    exists before the first basket, so 0-0 rows are treated as blank too.
    """
    h = pd.to_numeric(p.scoreHome, errors="coerce")
    a = pd.to_numeric(p.scoreAway, errors="coerce")
    blank = (h == 0) & (a == 0)
    h = h.mask(blank).ffill().fillna(0).astype(int)
    a = a.mask(blank).ffill().fillna(0).astype(int)
    changed = (h.diff().fillna(h) != 0) | (a.diff().fillna(a) != 0)
    s = pd.DataFrame({
        "game_id": game_id, "period": p.period, "clock": p.clock,
        "home_score": h, "away_score": a,
        "team": (h.diff().fillna(h) != 0).map({True: home, False: away})})[changed]
    s.insert(3, "elapsed_sec", [elapsed_sec(r.period, r.clock) for r in s.itertuples()])
    return s


def scoring_plays(game_id, home, away):
    p = retry(lambda: playbyplayv3.PlayByPlayV3(game_id=game_id, timeout=30).get_data_frames()[0])
    return scoring_rows(p, game_id, home, away), int(p.period.max())


def seasons(spec):
    """'2025-26' -> ['2025-26']; '1996-97..2024-25' -> every season in between, newest first."""
    if ".." not in spec:
        return [spec]
    a, b = (int(x[:4]) for x in spec.split(".."))
    return [f"{y}-{(y + 1) % 100:02d}" for y in range(max(a, b), min(a, b) - 1, -1)]


def download_season(con, season, season_type, limit=None):
    have = {r[0] for r in con.execute("SELECT game_id FROM games")}
    todo = [g for g in game_list(season, season_type).itertuples() if g.game_id not in have][:limit]
    print(f"{season} {season_type}: {len(todo)} new games")

    failed = []
    for i, g in enumerate(todo, 1):
        try:
            s, periods = scoring_plays(g.game_id, g.home, g.away)
        except Exception as e:
            print(f"{i}/{len(todo)} {g.game_id} FAILED: {e}")
            failed.append(g.game_id)
            continue
        final, box = (int(s.home_score.iloc[-1]), int(s.away_score.iloc[-1])), (int(g.home_pts), int(g.away_pts))
        drops = int(((s.home_score.diff() < 0) | (s.away_score.diff() < 0)).sum())
        if final != box or drops > 2:  # incomplete or garbled play-by-play: skip, next run retries
            print(f"{i}/{len(todo)} {g.game_id} SKIPPED: play-by-play ends {final} (box {box}), "
                  f"{drops} score drops")
            failed.append(g.game_id)
            continue
        with con:  # one transaction per game: a crash never leaves half a game
            con.execute("INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?)",
                        (g.game_id, season, season_type, g.game_date, g.home, g.away,
                         int(g.home_pts), int(g.away_pts), periods))
            s.to_sql("scores", con, if_exists="append", index=False)
        print(f"{i}/{len(todo)} {g.game_id} {g.game_date} {g.away} {g.away_pts} @ {g.home} {g.home_pts}"
              + (f" ({periods - 4}OT)" if periods > 4 else ""), flush=True)
        time.sleep(0.6)  # stay polite to stats.nba.com
    print(f"{season} done: {len(todo) - len(failed)} added, {len(failed)} failed" + (f" {failed}" if failed else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", required=True, nargs="+",
                    help="one or more seasons, e.g. 2025-26, or a range like 1996-97..2024-25 (fetched newest first)")
    ap.add_argument("--season-type", default="Regular Season", help='"Regular Season" or "Playoffs"')
    ap.add_argument("--limit", type=int, help="only fetch this many new games per season (for testing)")
    args = ap.parse_args()

    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)
    for season in [s for spec in args.season for s in seasons(spec)]:
        try:
            download_season(con, season, args.season_type, args.limit)
        except Exception as e:  # e.g. the game list itself failed: move on, a re-run picks it up
            print(f"{season} FAILED: {e}", flush=True)


if __name__ == "__main__":
    main()
