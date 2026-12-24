#!/usr/bin/env python3
"""Bootstrap 95% CIs on the headline statistics.

Resamples the 23 datasets with replacement 10,000 times. For each resample
recomputes:
- mean pairwise cross-LLM ARI
- mean feature-disagreement rate
- mean Jaccard
- mean within-LLM seed ARI

Reports point estimate + 95% CI for each.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.utils import ANALYSIS_DIR

N_BOOT = 10_000
RNG = np.random.default_rng(42)


def boot_ci(per_dataset: np.ndarray, name: str) -> tuple[float, float, float]:
    """Bootstrap a per-dataset statistic to a CI on its mean."""
    n = len(per_dataset)
    mean_obs = float(np.mean(per_dataset))
    samples = RNG.choice(per_dataset, size=(N_BOOT, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    print(f"{name:35s}  point={mean_obs:.4f}  95% CI=[{lo:.4f}, {hi:.4f}]")
    return mean_obs, lo, hi


def main():
    base = Path(ANALYSIS_DIR)

    # Cross-LLM ARI (per-dataset means already in CSV)
    cross_llm = pd.read_csv(base / "cross_llm" / "per_dataset_summary.csv")
    boot_ci(cross_llm["mean_ari"].to_numpy(), "Cross-LLM ARI mean")

    # Triage feature-disagreement rate per dataset
    triage = pd.read_csv(base / "triage_disagreement" / "per_dataset.csv")
    boot_ci(triage["feature_disagreement_rate"].to_numpy(), "Feature-disagreement rate")
    boot_ci(triage["name_disagreement_rate"].to_numpy(), "Name-disagreement rate")
    boot_ci(triage["mean_jaccard"].to_numpy(), "Mean Jaccard")

    # Within-LLM seed ARI (per (dataset, model) means)
    within = pd.read_csv(base / "within_llm_seed_variance" / "per_dataset_llm.csv")
    boot_ci(within.groupby("dataset")["mean_ari"].mean().to_numpy(), "Within-LLM seed ARI (mean over models)")

    # Save a summary CSV
    out_dir = base / "bootstrap_cis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for label, arr in [
        ("cross_llm_ari", cross_llm["mean_ari"].to_numpy()),
        ("feature_disagreement_rate", triage["feature_disagreement_rate"].to_numpy()),
        ("name_disagreement_rate", triage["name_disagreement_rate"].to_numpy()),
        ("mean_jaccard", triage["mean_jaccard"].to_numpy()),
        ("within_llm_seed_ari", within.groupby("dataset")["mean_ari"].mean().to_numpy()),
    ]:
        n = len(arr)
        samples = RNG.choice(arr, size=(N_BOOT, n), replace=True).mean(axis=1)
        out_rows.append({
            "statistic": label,
            "point_estimate": float(np.mean(arr)),
            "ci_low": float(np.percentile(samples, 2.5)),
            "ci_high": float(np.percentile(samples, 97.5)),
            "n_datasets": n,
            "n_bootstrap": N_BOOT,
        })
    pd.DataFrame(out_rows).to_csv(out_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
