"""Re-runnable downloader: every scoring play of every finished NFL regular-season game -> nfl/data/nfl.db.

    uv run nfl/download.py --season 2025
    uv run nfl/download.py --season 1999..2026        # a range, newest first

Data: nflverse play-by-play and schedules via nflreadpy (1999 onward). Games already in the database are skipped,
so re-running only adds new games. Play-by-play is posted a day or so after a game; until then the game is skipped
and the next run picks it up.
"""
import argparse
import sqlite3
from pathlib import Path

import nflreadpy as nfl
import polars as pl

DB = Path(__file__).parent / "data" / "nfl.db"
SCHEMA = """
CREATE TABLE IF NOT EXISTS games(
    game_id TEXT PRIMARY KEY, season TEXT, season_type TEXT, week INT, game_date TEXT,
    home TEXT, away TEXT, home_pts INT, away_pts INT, periods INT, home_rest INT, away_rest INT);
CREATE TABLE IF NOT EXISTS scores(
    game_id TEXT, period INT, clock TEXT, elapsed_sec REAL,
    home_score INT, away_score INT, team TEXT);
CREATE INDEX IF NOT EXISTS scores_game ON scores(game_id);
"""
QTR = 900  # 15-minute quarters
PBP_COLS = ["game_id", "play_id", "qtr", "quarter_seconds_remaining", "total_home_score", "total_away_score", "timeout"]


def ot_len(season):
    """Regular-season overtime: 15 minutes through 2016, 10 minutes since 2017."""
    return 900 if int(season) < 2017 else 600


def elapsed_sec(period, sec_left, season):
    """Seconds since kickoff with `sec_left` on the clock in `period` (5 = overtime)."""
    if period <= 4:
        return (period - 1) * QTR + QTR - sec_left
    n = ot_len(season)
    return 4 * QTR + (period - 5) * n + n - sec_left


def scoring_rows(p, game_id, home, away, season):
    """Rows of one game's play-by-play where the score changed.

    The clock is read at the snap but the score is the one after the play, so each score is timed when its play
    ended: the next play's clock, or 0:00 if the quarter ran out first.

    Play ids are not reliably in game order (a timeout called before a field goal, or a play snapped at 2:19, can be
    listed after a field goal at 2:12, carrying the older score), so rows are ordered by the clock, with play id
    breaking ties. Timeouts and rows without a clock (plays that "did not occur") carry no new score and are dropped.
    """
    p = p.filter((pl.col("timeout").fill_null(0) == 0) & pl.col("quarter_seconds_remaining").is_not_null()).sort(
        ["qtr", "quarter_seconds_remaining", "play_id"], descending=[False, True, False])
    q, left = p["qtr"].cast(int).to_list(), p["quarter_seconds_remaining"].to_list()
    h, a = p["total_home_score"].cast(int).to_list(), p["total_away_score"].cast(int).to_list()
    rows, ph, pa = [], 0, 0
    for i in range(len(q)):
        if (h[i], a[i]) == (ph, pa):
            continue
        end = min(left[i + 1], left[i]) if i + 1 < len(q) and q[i + 1] == q[i] else 0
        rows.append((game_id, q[i], f"{int(end) // 60}:{int(end) % 60:02d}", elapsed_sec(q[i], end, season),
                     h[i], a[i], home if h[i] != ph else away))
        ph, pa = h[i], a[i]
    return rows


def seasons(spec):
    """'2025' -> ['2025']; '1999..2025' -> every season in between, newest first."""
    if ".." not in spec:
        return [spec]
    a, b = (int(x) for x in spec.split(".."))
    return [str(y) for y in range(max(a, b), min(a, b) - 1, -1)]


def download_season(con, season, limit=None):
    sched = nfl.load_schedules([int(season)]).filter(
        (pl.col("game_type") == "REG") & pl.col("home_score").is_not_null())     # finished games only
    have = {r[0] for r in con.execute("SELECT game_id FROM games")}
    todo = sched.filter(~pl.col("game_id").is_in(list(have))).sort("game_id").head(limit or len(sched))
    print(f"{season}: {len(todo)} new games", flush=True)
    if todo.is_empty():
        return
    pbp = nfl.load_pbp([int(season)]).select(PBP_COLS).filter(pl.col("game_id").is_in(todo["game_id"].to_list()))
    plays = {k[0]: v for k, v in pbp.partition_by("game_id", as_dict=True).items()}

    failed = []
    for g in todo.iter_rows(named=True):
        gid = g["game_id"]
        if gid not in plays:
            failed.append(gid)
            continue
        s = scoring_rows(plays[gid], gid, g["home_team"], g["away_team"], season)
        final = (s[-1][4], s[-1][5]) if s else (0, 0)
        drops = sum(b[4] < a[4] or b[5] < a[5] for a, b in zip(s, s[1:]))
        # Incomplete or garbled: skip (the next run retries). A drop in the running score almost always means
        # garbled rows here, not a real correction, so unlike the NBA downloader no drops are allowed.
        if final != (g["home_score"], g["away_score"]) or drops:
            print(f"  {gid} SKIPPED: play-by-play ends {final} (final {g['home_score']}-{g['away_score']}), "
                  f"{drops} score drops")
            failed.append(gid)
            continue
        with con:  # one transaction per game: a crash never leaves half a game
            con.execute("INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (gid, season, "REG", g["week"], g["gameday"], g["home_team"], g["away_team"],
                         g["home_score"], g["away_score"], int(plays[gid]["qtr"].max()), g["home_rest"], g["away_rest"]))
            con.executemany("INSERT INTO scores VALUES (?,?,?,?,?,?,?)", s)
    print(f"{season} done: {len(todo) - len(failed)} added, {len(failed)} skipped" + (f" {failed}" if failed else ""),
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", required=True, nargs="+", help="e.g. 2025, or a range like 1999..2025 (newest first)")
    ap.add_argument("--limit", type=int, help="only add this many new games per season (for testing)")
    args = ap.parse_args()

    nfl.config.update_config(cache_mode="off")   # a season of play-by-play is ~50k rows x 370 columns; don't hoard
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)
    for season in [s for spec in args.season for s in seasons(spec)]:
        try:
            download_season(con, season, args.limit)
        except Exception as e:  # e.g. a season file failed to load: move on, a re-run picks it up
            print(f"{season} FAILED: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
