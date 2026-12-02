"""Small helpers shared by every project: paths, cached downloads, figures and baselines.

Keeping these in one place means each project script only contains the modelling
work, and every project saves figures and finds its data the same way.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files; scripts never block on a window
import matplotlib.pyplot as plt  # noqa: E402

RANDOM_STATE = 42

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MLF_DATA_DIR", REPO_ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("MLF_OUTPUT_DIR", REPO_ROOT / "outputs"))


def data_path(filename: str) -> Path:
    """Return the path of a local dataset, with a clear message if it is missing."""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{filename} not found in {DATA_DIR}. See data/README.md for where to get it."
        )
    return path


def fetch(url: str, filename: str) -> Path:
    """Download a public file once and reuse the cached copy on later runs."""
    path = DATA_DIR / filename
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url}")
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 (fixed, public URLs only)
        tmp.replace(path)
    return path


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Save a figure to outputs/<name>.png and free its memory."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Saved figure: {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")
    return path


def print_header(title: str) -> None:
    print(f"\n=== {title} ===")
