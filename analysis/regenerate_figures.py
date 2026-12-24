#!/usr/bin/env python3
"""Regenerate Figures 1, 2 and 4.

Fig 1 (cross_llm_agreement_heatmap): the diagonal was blank. It is now the
    within-model seed-pair ARI for that model, which is the baseline the paper
    reports in Section 8.1, so the diagonal reads as within-model
    agreement against off-diagonal cross-model agreement.
Fig 2 (cross_llm_agreement_per_dataset): was a bar chart with symmetric +/-1 SD
    error bars, which overshoot the ARI bound of 1.0 (vertebral reached 1.11).
    Replaced with a boxplot, whose whiskers are bounded by observed data. This
    also makes the caption ("Each box summarises pairwise ARI") correct.
Fig 4 (triage_jaccard_per_dataset): fonts enlarged, in-plot title removed.

Fig 3 is regenerated separately by regenerate_triage_figure.py.

Run:  python analysis/regenerate_figures.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR, FIGURES_DIR, save_figure  # noqa: E402

PAPER = _HERE.parent / "paper"
ORDER = ["Llama 3.3 70B", "Llama 4 Scout", "GPT-OSS 120B", "GPT-OSS 20B", "Qwen3 32B"]
LBL, TICK = 12, 11


def copy_out(name: str) -> None:
    for ext in ("pdf", "png"):
        s = FIGURES_DIR / f"{name}.{ext}"
        if s.exists():
            shutil.copy2(s, PAPER / f"{name}.{ext}")


def fig1() -> None:
    m = pd.read_csv(ANALYSIS_DIR / "cross_llm" / "mean_ari_matrix.csv", index_col=0)
    w = (pd.read_csv(ANALYSIS_DIR / "within_llm_seed_variance" / "per_dataset_llm.csv")
           .groupby("model")["mean_ari"].mean())
    m = m.reindex(index=ORDER, columns=ORDER)
    for md in ORDER:                      # fill the diagonal with within-model ARI
        m.loc[md, md] = float(w[md])

    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(m.values, cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(ORDER))); ax.set_yticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER, rotation=40, ha="right", fontsize=TICK)
    ax.set_yticklabels(ORDER, fontsize=TICK)
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=TICK,
                    color="black",
                    fontweight="bold" if i == j else "normal")
    cb = fig.colorbar(im, ax=ax, shrink=0.82)
    cb.set_label("Mean ARI", fontsize=LBL); cb.ax.tick_params(labelsize=TICK)
    fig.tight_layout()
    save_figure(fig, "cross_llm_agreement_heatmap"); copy_out("cross_llm_agreement_heatmap")
    print("  fig1 diagonal (within-model ARI):",
          ", ".join(f"{k.split()[0]} {w[k]:.2f}" for k in ORDER))


def fig2() -> None:
    d = pd.read_csv(ANALYSIS_DIR / "cross_llm" / "pairwise_ari_all.csv")
    order = d.groupby("dataset")["ari"].mean().sort_values().index.tolist()
    data = [d.loc[d.dataset == ds, "ari"].values for ds in order]

    fig, ax = plt.subplots(figsize=(10, 7))
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.62,
                    medianprops=dict(color="black", linewidth=1.3),
                    flierprops=dict(marker="o", markersize=2.5, alpha=0.45))
    for b in bp["boxes"]:
        b.set_facecolor("steelblue"); b.set_alpha(0.75); b.set_edgecolor("black")
    ax.set_yticklabels(order, fontsize=TICK)
    ax.tick_params(axis="x", labelsize=TICK)
    ax.set_xlabel("Pairwise cross-LLM ARI", fontsize=LBL)
    ax.set_xlim(-0.25, 1.02)
    # Use the dataset-level (macro) mean, matching the bootstrap in Section 8.1
    # which reports 0.54. A pooled mean over all pairwise comparisons gives 0.54
    # as well but weights datasets by their surviving pair count.
    macro = pd.read_csv(ANALYSIS_DIR / "cross_llm" / "per_dataset_summary.csv")["mean_ari"].mean()
    ax.axvline(macro, color="firebrick", linestyle="--", alpha=0.75,
               label=f"Overall mean = {macro:.2f}")
    ax.legend(fontsize=TICK, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "cross_llm_agreement_per_dataset"); copy_out("cross_llm_agreement_per_dataset")
    hi = max(np.max(x) for x in data)
    print(f"  fig2 boxplot: max plotted ARI = {hi:.4f} (bound 1.0)")


def fig4() -> None:
    p = pd.read_csv(ANALYSIS_DIR / "triage_disagreement" / "per_dataset.csv")
    p = p.sort_values("mean_jaccard")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(p)), p["mean_jaccard"], color="steelblue",
            edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(p))); ax.set_yticklabels(p["dataset"], fontsize=TICK)
    ax.tick_params(axis="x", labelsize=TICK)
    ax.set_xlabel("Mean pairwise Jaccard of top-concept feature sets", fontsize=LBL)
    ax.set_xlim(0, 1.0)
    ax.axvline(p["mean_jaccard"].mean(), color="firebrick", linestyle="--", alpha=0.75,
               label=f"Mean = {p['mean_jaccard'].mean():.2f}")
    ax.legend(fontsize=TICK, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "triage_jaccard_per_dataset"); copy_out("triage_jaccard_per_dataset")


if __name__ == "__main__":
    fig1(); fig2(); fig4()
