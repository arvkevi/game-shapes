# game-shapes

The code behind the blog post *Six Ways an NBA Game Unfolds*. Every NBA regular-season game since 1996-97 (and, in
`nfl/`, every NFL game since 1999) becomes a point-differential curve: the score margin at each minute. The curves
show each team's season and sort every game into one of six shapes: Comeback, Close all game, Second-half pull-away,
Early lead held, Steady runaway, and Blowout.

## Reproduce the post

You need [uv](https://docs.astral.sh/uv/), which installs Python and every dependency from `uv.lock`.

```sh
uv sync

# 1. Data (not in the repo). Both downloaders skip games they already have, so re-run one to resume it.
uv run download.py --season 1996-97..2025-26   # NBA: about 9 hours (stats.nba.com, one request every 0.6 s)
uv run nfl/download.py --season 1999..2025     # NFL: a few minutes (nflverse)

# 2. Every number quoted in the post, in post order
uv run post_stats.py
uv run nfl/post_stats.py

# 3. The figures (PNGs) and executed notebooks
uv run report.py --all                         # figures/<season>/, figures/all-seasons/, reports/
uv run nfl/report.py --all                     # nfl/figures/..., nfl/reports/
```

- The post uses 35,525 NBA games (1,229 in 2025-26) and 6,936 NFL games (6,921 decided; ties have no winner's side).
  The downloaders skip a game whose play-by-play doesn't end at the final score or has the score going backwards, which
  is why a few seasons are a game or two short.
- stats.nba.com often refuses requests from cloud servers and VPNs. Run the NBA download from a home connection.
- The six shapes are fit once with k-means on every season and frozen in `shapes.csv` (`nfl/shapes.csv`), so a re-run
  sorts games into exactly the post's shapes. Delete the file to refit them from your download.
- Only the figures in the post are committed (`figures/2025-26/`, `figures/all-seasons/`,
  `nfl/figures/all-seasons/`). `report.py` writes every other season.

## What's here

- `download.py`: the game list and play-by-play from stats.nba.com via [`nba_api`](https://github.com/swar/nba_api)
  into `data/nba.db`. Each game goes in its own transaction, so you can stop it at any time.
  - `games`: one row per game: home, away, final score, periods.
  - `scores`: one row per scoring play. `clock` is the raw `PT11M50.00S` game clock; `elapsed_sec` is seconds since
    tip-off.
- `curves.py`: `grid()` gives the margin at each minute (or each quarter with `step_min=12`); `shape_centers()` and
  `nearest_shape()` give the six shapes and sort games into them; `game_metrics()` gives the time-weighted mean and
  standard deviation of the margin, the biggest deficit and lead, lead changes, and when the winner took the lead for
  good. `uv run curves.py` runs its self-check.
- Notebooks, run for any season by `report.py --season 2003-04`. Each saves its charts to `figures/<season>/`.
  - `01_team_seasons`: each team's season as margin curves.
  - `02_game_shapes`: the six shapes, how each team won and lost.
  - `03_follow_ups`: when a lead is safe, late-game lead shrinkage, a swing measure, back-to-backs.
  - `04_scoring_droughts`: scoring droughts (not in the post).
  - `across_seasons` (run once by `--all`): why six shapes, the shape mix by season, the best season to watch.
    Saves to `figures/all-seasons/`.
- `plotstyle.py`: the shared chart style (team colors, titles, PNG export at 200 dpi).
- `post_stats.py`: every NBA number in the post.
- `export_blog_data.py` (`nfl/export_blog_data.py`): JSON for the post's interactive charts. It writes into the blog's
  repo, expected next to this one at `../arvkevi.github.io`.
- `seq_pilot.py`: a side experiment (not in the post): does a game's history predict the next score beyond the
  scoreboard? It needs two extra packages: `uv run --with torch --with xgboost seq_pilot.py` (about 20 minutes).
- `nfl/`: the same analysis for the NFL, as a fully separate module with its own downloader, database and notebooks.
  See [`nfl/README.md`](nfl/README.md).

## Data

NBA data comes from stats.nba.com through [`nba_api`](https://github.com/swar/nba_api) and is subject to the NBA's
terms of use, so it isn't redistributed here. NFL data comes from [nflverse](https://github.com/nflverse) through
[`nflreadpy`](https://github.com/nflverse/nflreadpy).

## License

MIT, see [`LICENSE`](LICENSE). It covers the code, notebooks, shapes and figures in this repo, not the NBA or
NFL data.
