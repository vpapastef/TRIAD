#!/usr/bin/env python3
"""
Paired within-vs-cross-LLM ARI difference (dataset-clustered).

Cross-LLM and within-LLM seed-pair ARI are computed on the same 23 datasets, so
the appropriate comparison is paired. This reports the per-dataset
within-minus-cross difference, a dataset-clustered bootstrap CI, and paired
tests, a stronger and more correct statement than the non-overlap of the two
marginal confidence intervals.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from utils import ANALYSIS_DIR  # noqa: E402


def run_analysis():
    cross = (pd.read_csv(ANALYSIS_DIR / "cross_llm" / "per_dataset_summary.csv")
             [["dataset", "mean_ari"]].rename(columns={"mean_ari": "cross"}))
    wl = pd.read_csv(ANALYSIS_DIR / "within_llm_seed_variance" / "per_dataset_llm.csv")
    within = (wl.groupby("dataset")["mean_ari"].mean().reset_index()
              .rename(columns={"mean_ari": "within"}))
    m = cross.merge(within, on="dataset")
    d = (m["within"] - m["cross"]).values
    n = len(d)

    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(d, n, replace=True).mean() for _ in range(10000)])
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    _, p_t = stats.ttest_rel(m["within"], m["cross"])
    _, p_w = stats.wilcoxon(d)

    print(f"n datasets = {n}")
    print(f"paired within-minus-cross ARI diff = {d.mean():.3f}  "
          f"95% dataset-clustered bootstrap CI [{ci_lo:.3f}, {ci_hi:.3f}]")
    print(f"paired t p = {p_t:.2g}; Wilcoxon p = {p_w:.2g}; "
          f"within > cross on {int((d > 0).sum())}/{n} datasets")

    out = ANALYSIS_DIR / "paired_ari_difference"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(n=n, diff=float(d.mean()), ci_lo=float(ci_lo), ci_hi=float(ci_hi),
                       p_t=float(p_t), p_wilcoxon=float(p_w),
                       n_within_gt_cross=int((d > 0).sum()))]).to_csv(out / "summary.csv", index=False)
    print(f"saved -> {out}")


if __name__ == "__main__":
    run_analysis()
