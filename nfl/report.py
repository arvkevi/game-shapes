"""Run the NFL analysis notebooks for any season in nfl/data/nfl.db.

    uv run nfl/report.py --season 2012              # one season
    uv run nfl/report.py --season 1999..2025        # a range
    uv run nfl/report.py --all                      # every season in the database, then across_seasons.ipynb once

Executed notebooks go to nfl/reports/<season>/, figures to nfl/figures/<season>/
(across_seasons: nfl/reports/, nfl/figures/all-seasons/).
"""
import argparse
import os
import sqlite3
from pathlib import Path

import nbclient
import nbformat

from download import DB, seasons

ROOT = Path(__file__).parent
NOTEBOOKS = sorted(ROOT.glob("0*_*.ipynb"))
ACROSS = ROOT / "across_seasons.ipynb"   # cross-season comparison: runs once, with --all


def execute(path, out, label):
    out.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(path, as_version=4)
    try:
        nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3",
                                resources={"metadata": {"path": str(ROOT)}}).execute()
        print(f"{label}  {path.name}  ok", flush=True)
    except nbclient.exceptions.CellExecutionError as e:   # keep going; the saved copy shows the failing cell
        print(f"{label}  {path.name}  FAILED: {str(e).strip().splitlines()[-1]}", flush=True)
    nbformat.write(nb, out / path.name)


def run(season):
    os.environ["SEASON"] = season          # the notebooks read it; the kernel inherits the environment
    for path in NOTEBOOKS:
        execute(path, ROOT / "reports" / season, season)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", nargs="+", default=[], help="e.g. 2012, or a range like 1999..2025")
    ap.add_argument("--all", action="store_true", help="every regular season in nfl/data/nfl.db")
    args = ap.parse_args()
    todo = [s for spec in args.season for s in seasons(spec)]
    if args.all:
        con = sqlite3.connect(DB)
        todo = [r[0] for r in con.execute(
            "SELECT season FROM games WHERE season_type = 'REG' GROUP BY season ORDER BY season")]
    if not todo:
        ap.error("give --season or --all")
    for season in todo:
        run(season)
    if args.all:
        execute(ACROSS, ROOT / "reports", "all seasons")


if __name__ == "__main__":
    main()
