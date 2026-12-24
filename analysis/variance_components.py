#!/usr/bin/env python3
"""Variance-components ANOVA on triage disagreement.

Decomposes the variance of pairwise feature-disagreement records into:
- LLM-pair effect (which two LLMs are being compared)
- Dataset effect (which dataset)
- Seed effect (which random seed)
- Anomaly-within-dataset effect
- Residual

Reports the proportion of total variance attributable to each. The headline
question: how much of the analyst-facing variance is driven by
LLM choice vs. dataset vs. seed noise?
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.utils import ANALYSIS_DIR


def variance_components_oneway(df: pd.DataFrame, factor: str, value: str) -> tuple[float, float]:
    """Decompose y = mu + alpha[factor] + eps into between-group and within-group variance.

    Returns (var_between, var_within) using a method-of-moments estimator
    appropriate for unbalanced designs.
    """
    means = df.groupby(factor)[value].mean()
    overall = df[value].mean()
    grand_var = df[value].var(ddof=1)
    n_groups = len(means)
    if n_groups < 2:
        return 0.0, grand_var
    n_per_group = df.groupby(factor)[value].count()
    n_avg = float(n_per_group.mean())
    ss_between = float(((means - overall) ** 2 * n_per_group).sum())
    ss_within = float(((df[value] - df[factor].map(means)) ** 2).sum())
    df_b = n_groups - 1
    df_w = len(df) - n_groups
    ms_between = ss_between / max(1, df_b)
    ms_within = ss_within / max(1, df_w)
    var_between = max(0.0, (ms_between - ms_within) / max(1.0, n_avg))
    var_within = ms_within
    return var_between, var_within


def expand_to_pairwise(records: pd.DataFrame) -> pd.DataFrame:
    """Each input row has top-group columns per LLM; expand into per-pair rows."""
    llm_cols = [c for c in records.columns if c.startswith("top_group_")]
    llms = [c.replace("top_group_", "") for c in llm_cols]
    pairs = []
    for _, row in records.iterrows():
        for i in range(len(llms)):
            for j in range(i + 1, len(llms)):
                gi = row[llm_cols[i]]
                gj = row[llm_cols[j]]
                if pd.isna(gi) or pd.isna(gj):
                    continue
                pairs.append({
                    "dataset": row["dataset"],
                    "seed": row["seed"],
                    "anomaly_idx": row["anomaly_idx"],
                    "llm_pair": " | ".join(sorted([llms[i], llms[j]])),
                    "name_disagreement": 1.0 if gi != gj else 0.0,
                })
    return pd.DataFrame(pairs)


def main():
    base = Path(ANALYSIS_DIR)
    records = pd.read_csv(base / "triage_disagreement" / "records.csv")

    # Pairwise records have one row per (dataset, seed, anomaly, llm_pair)
    # Reshape: detect the 'feature_disagreement' column or build it
    if "feature_disagreement" not in records.columns:
        # Older schema uses per-dataset summary; bail gracefully
        print("records.csv does not have feature_disagreement column; skipping ANOVA.")
        return

    df = records.copy()
    df["feature_disagreement"] = df["feature_disagreement"].astype(float)

    if "llm_pair" not in df.columns and "llm1" in df.columns and "llm2" in df.columns:
        df["llm_pair"] = df.apply(lambda r: " | ".join(sorted([r["llm1"], r["llm2"]])), axis=1)

    # Per-factor variance (one-way decomposition; treats other factors as residual)
    factors_to_test = ["dataset", "seed"]
    if "llm_pair" in df.columns:
        factors_to_test.append("llm_pair")

    grand_var = float(df["feature_disagreement"].var(ddof=1))

    rows = []
    for factor in factors_to_test:
        if factor in df.columns:
            vb, vw = variance_components_oneway(df, factor, "feature_disagreement")
            rows.append({
                "factor": factor,
                "var_between_groups": vb,
                "var_within_groups": vw,
                "var_explained_pct": 100 * vb / max(1e-12, vb + vw),
                "icc_one_way": vb / max(1e-12, vb + vw),
            })

    out_dir = base / "variance_components"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)

    print("=== ONE-WAY VARIANCE DECOMPOSITION (feature-disagreement) ===")
    print(f"Total variance of feature-disagreement: {grand_var:.4f}")
    print()
    print(summary.to_string(index=False))

    # LLM-pair-level analysis on name-disagreement (expand to per-pair rows)
    print("\n=== LLM-PAIR ANALYSIS (name-disagreement) ===")
    pairs = expand_to_pairwise(records)
    pairs.to_csv(out_dir / "pairwise_name_disagreement.csv", index=False)
    pair_grand_var = float(pairs["name_disagreement"].var(ddof=1))
    print(f"Total variance of pairwise name-disagreement: {pair_grand_var:.4f}")
    rows2 = []
    for factor in ["dataset", "seed", "llm_pair"]:
        vb, vw = variance_components_oneway(pairs, factor, "name_disagreement")
        rows2.append({
            "factor": factor,
            "var_between_groups": vb,
            "var_within_groups": vw,
            "var_explained_pct": 100 * vb / max(1e-12, vb + vw),
            "icc_one_way": vb / max(1e-12, vb + vw),
        })
    summary2 = pd.DataFrame(rows2)
    summary2.to_csv(out_dir / "summary_pairwise.csv", index=False)
    print(summary2.to_string(index=False))


if __name__ == "__main__":
    main()
