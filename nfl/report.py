"""Run nfl/across_seasons.ipynb, which draws the NFL figures in the post.

    uv run nfl/report.py

The executed notebook goes to nfl/reports/, its figures to nfl/figures/all-seasons/.
"""
from pathlib import Path

import nbclient
import nbformat

ROOT = Path(__file__).parent

if __name__ == "__main__":
    nb = nbformat.read(ROOT / "across_seasons.ipynb", as_version=4)
    nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    (ROOT / "reports").mkdir(exist_ok=True)
    nbformat.write(nb, ROOT / "reports" / "across_seasons.ipynb")
    print("nfl/across_seasons.ipynb ok")
