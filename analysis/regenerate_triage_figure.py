#!/usr/bin/env python3
"""Regenerate the per-dataset triage-disagreement figure on the per-pair estimator.

The figure plots the per-pair estimator, matching the rate the manuscript reports in
the text that cites it. An any-pair rollup over the same records gives a visibly
different per-dataset picture, so the two estimators must not be mixed between the
text and the figure.

Axis and tick fonts are enlarged. Output overwrites results/analysis/figures/triage_disagreement_per_dataset.{pdf,png}
and a copy is placed in paper/ where main.tex reads it from.

Run:  python analysis/regenerate_triage_figure.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR, FIGURES_DIR, save_figure  # noqa: E402

TAU_J = 0.5


def main() -> None:
    src = ANALYSIS_DIR / "granularity_matched" / "per_pair_records.csv"
    df = pd.read_csv(src)
    cross = df[df.arm == "cross_llm"]

    per_ds = (cross.groupby("dataset")["disagree"].mean()
                   .sort_values().rename("rate").reset_index())
    mean_rate = per_ds["rate"].mean()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(per_ds)), per_ds["rate"],
            color="coral", edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(per_ds)))
    ax.set_yticklabels(per_ds["dataset"], fontsize=11)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel(f"Per-pair triage disagreement rate (Jaccard < {TAU_J})", fontsize=12)
    ax.set_xlim(0, 1.0)
    ax.axvline(mean_rate, color="black", linestyle="--", alpha=0.6,
               label=f"Mean = {mean_rate:.1%}")
    ax.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "triage_disagreement_per_dataset")

    for ext in ("pdf", "png"):
        s = FIGURES_DIR / f"triage_disagreement_per_dataset.{ext}"
        d = _HERE.parent / "paper" / f"triage_disagreement_per_dataset.{ext}"
        if s.exists():
            shutil.copy2(s, d)
            print(f"  copied -> {d}")

    print(f"\n  datasets plotted      : {len(per_ds)}")
    print(f"  mean per-pair rate    : {mean_rate:.1%}")
    print(f"  datasets at >= 50%    : {(per_ds['rate'] >= 0.5).sum()}")
    print(f"  range                 : {per_ds['rate'].min():.1%} - {per_ds['rate'].max():.1%}")


if __name__ == "__main__":
    main()
