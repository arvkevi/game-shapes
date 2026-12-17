# NFL module

The same questions as the NBA module, asked of the NFL: each game as a point-differential curve, each team's season,
the recurring game shapes, team personalities, when a lead is safe, and how the game changed across seasons.
The code here is fully separate from the NBA code (its own downloader, database, curves, style and notebooks); the
two only share the project's Python environment. Run from the project root:

```sh
uv run nfl/download.py --season 2025            # every scoring play -> nfl/data/nfl.db; re-run to add only new games
uv run nfl/download.py --season 1999..2026      # a range, newest first (a few minutes for all of it)
uv run nfl/report.py --season 2012              # run the three notebooks for a season -> nfl/reports/, nfl/figures/<season>/
uv run nfl/report.py --all                      # every season in the database, then across_seasons once
uv run nfl/curves.py                            # self-check
uv run nfl/post_stats.py                        # every NFL number quoted in the blog post
uv run nfl/export_blog_data.py                  # JSON for the post's interactive charts (into ../arvkevi.github.io)
```

- `download.py`: schedules and play-by-play from [nflverse](https://github.com/nflverse) via
  [`nflreadpy`](https://github.com/nflverse/nflreadpy), regular seasons from 1999 (nflverse's first). One file per
  season, so a full download takes minutes. A game is skipped (and retried on the next run) if its play-by-play isn't
  posted yet, doesn't end at the final score, or has the running score go down anywhere, which here means garbled rows.
  That leaves out 32 of the 7,161 finished games through week 14 of 2026 (0.4%).
- Two quirks of the play-by-play, handled in `scoring_rows`:
  - The clock is read at the snap but the score is the one after the play, so each score is timed when its play
    ended: the next play's clock.
  - Play ids aren't reliably in game order (timeouts especially), so plays are ordered by the clock, and timeouts and
    plays with no clock are dropped.
- `data/nfl.db`:
  - `games`: one row per game: season (e.g. `2025` for the 2025-26 season), week, date, home, away, final score,
    periods (5 = overtime), and each team's days of rest from the schedule.
  - `scores`: one row per change in the score. `clock` is time left in the period when the scoring play ended;
    `elapsed_sec` is seconds since kickoff (overtime is 15 minutes through 2016, 10 since).
- `curves.py`: as in the NBA module, on a 60-minute grid (61 points; `step_min=15` for quarters). Ties have no winner:
  neither side gets `won=True`, so they drop out of anything drawn from the winner's side.
- Notebooks:
  - `01_team_seasons`: each team's season as margin curves.
  - `02_game_shapes`: the six shapes, how each team won and lost, team personalities, games decided in the final two minutes.
  - `03_follow_ups`: when a lead is safe and late-game lead shrinkage (both on a five-season window, since one season
    of about 270 games is too few), a swing measure, and rest disadvantage (the NFL's back-to-back).
  - `across_seasons`: why six shapes, the shape mix by season, best season to watch, late finishes, games won from behind.
- Shapes are fit once on every decided game from 1999 to 2025 (6,921) and saved to `shapes.csv`. The checks
  (in `02_game_shapes`) pick six, and they are the same six stories as the NBA's.
- Differences from the NBA module's cutoffs: "final 30 seconds" becomes the final two minutes (or overtime), a blowout
  tag is a 17-point win (three scores), back-to-backs become a rest disadvantage of three or more days. Comebacks stay
  at a 10-point deficit.
