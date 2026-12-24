"""Shared utilities for analysis scripts."""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Path constants
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
ANALYSIS_DIR = RESULTS_DIR / "analysis"
DATASETS_DIR = PROJECT_ROOT / "datasets"
CONCEPTS_DIR = RESULTS_DIR / "concepts"
FIGURES_DIR = ANALYSIS_DIR / "figures"
TABLES_DIR = ANALYSIS_DIR / "tables"

SEEDS = [42, 123, 456, 512, 789]


def get_all_datasets() -> list[str]:
    """Return sorted list of all dataset names."""
    return sorted(d.name for d in CONCEPTS_DIR.iterdir() if d.is_dir())


def load_metadata(dataset: str) -> dict:
    """Load metadata.json for a dataset."""
    with open(DATASETS_DIR / dataset / "metadata.json") as f:
        return json.load(f)


def load_all_concepts(dataset: str) -> dict[int, list[dict]]:
    """Load concept JSONs for all seeds of a dataset. Returns {seed: concepts_list}."""
    result = {}
    for seed in SEEDS:
        path = CONCEPTS_DIR / dataset / f"seed_{seed}.json"
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            result[seed] = data["concepts"]
    return result


def setup_matplotlib():
    """Configure matplotlib for publication-quality figures."""
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def save_figure(fig: plt.Figure, name: str):
    """Save figure as PDF and PNG to results/analysis/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    fig.savefig(FIGURES_DIR / f"{name}.png")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / name}.pdf")


def save_latex_table(tex: str, filename: str):
    """Save LaTeX table snippet to results/analysis/tables/."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / filename
    with open(path, "w") as f:
        f.write(tex)
    print(f"  Saved: {path}")


def model_to_slug(model: str) -> str:
    """Convert an LLM model identifier to its on-disk slug."""
    return model.replace(":", "_").replace("/", "_")
