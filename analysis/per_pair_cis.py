#!/usr/bin/env python3
"""Dataset-clustered 95% CIs on the per-pair triage-disagreement rates.

Reports the disagreement rate for a single backbone swap, which is the quantity a
practitioner faces when changing one foundation model for another. The alternative
estimator, an "any pair among the ten backbone pairs disagrees" rollup, is computed
alongside it for comparison.

Method matches analysis/bootstrap_cis.py exactly so the new CIs are computed the
same way as every other CI in the study: resample the datasets with
replacement N_BOOT times, take the mean of the per-dataset rate each time, and
report the 2.5/97.5 percentiles. RNG seed 42, as there.

Input:  results/analysis/granularity_matched/per_pair_records.csv
        (produced by analysis/granularity_matched_reanalysis.py)
Output: results/analysis/granularity_matched/per_pair_cis.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.utils import ANALYSIS_DIR  # noqa: E402

N_BOOT = 10_000
RNG = np.random.default_rng(42)   # same seed as bootstrap_cis.py


def boot_ci(per_dataset: np.ndarray) -> tuple[float, float, float]:
    n = len(per_dataset)
    mean_obs = float(np.mean(per_dataset))
    samples = RNG.choice(per_dataset, size=(N_BOOT, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return mean_obs, float(lo), float(hi)


def rates(df: pd.DataFrame, arm: str) -> np.ndarray:
    """Per-dataset disagreement rate for one arm."""
    return df[df.arm == arm].groupby("dataset")["disagree"].mean().to_numpy()


def excess(df: pd.DataFrame) -> np.ndarray:
    """Per-dataset (cross - within), datasets where both arms exist."""
    p = df.groupby(["dataset", "arm"])["disagree"].mean().unstack()
    p = p.dropna(subset=["cross_llm", "within_llm"])
    return (p["cross_llm"] - p["within_llm"]).to_numpy()


def main() -> None:
    src = Path(ANALYSIS_DIR) / "granularity_matched" / "per_pair_records.csv"
    df = pd.read_csv(src)

    # The paper's own estimator, for the ladder's top row.
    roll = pd.concat([
        df[df.arm == "cross_llm"]
          .groupby(["dataset", "seed", "anomaly_idx"])["disagree"].max()
          .reset_index().assign(arm="cross_llm"),
        df[df.arm == "within_llm"]
          .groupby(["dataset", "seed", "anomaly_idx", "a"])["disagree"].max()
          .reset_index().assign(arm="within_llm"),
    ])

    arms = [
        ("any-pair rollup", roll),
        ("per-pair", df),
        ("per-pair, concept-count matched", df[df.k_a == df.k_b]),
    ]

    rows = []
    for label, d in arms:
        c, c_lo, c_hi = boot_ci(rates(d, "cross_llm"))
        w, w_lo, w_hi = boot_ci(rates(d, "within_llm"))
        e, e_lo, e_hi = boot_ci(excess(d))
        n_cross = int((d.arm == "cross_llm").sum())
        n_within = int((d.arm == "within_llm").sum())
        rows.append(dict(estimator=label,
                         cross=c, cross_lo=c_lo, cross_hi=c_hi,
                         within=w, within_lo=w_lo, within_hi=w_hi,
                         excess_pp=e * 100, excess_lo_pp=e_lo * 100, excess_hi_pp=e_hi * 100,
                         n_cross_comparisons=n_cross, n_within_comparisons=n_within))
        print(f"{label}")
        print(f"  cross   {c:6.1%}  95% CI [{c_lo:.1%}, {c_hi:.1%}]   n = {n_cross:,}")
        print(f"  within  {w:6.1%}  95% CI [{w_lo:.1%}, {w_hi:.1%}]   n = {n_within:,}")
        print(f"  excess  {e*100:5.1f} pp  95% CI [{e_lo*100:.1f}, {e_hi*100:.1f}]")
        print()

    out = Path(ANALYSIS_DIR) / "granularity_matched" / "per_pair_cis.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
