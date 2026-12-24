#!/usr/bin/env python3
"""
Consensus Coherence Analysis (objective metrics).

Compares the consensus partition against each individual LLM partition on
three statistical quality metrics, per dataset:

  1. Within/cross feature correlation ratio (higher = tighter groups)
  2. Mean within-group feature correlation (absolute)
  3. Group size Gini coefficient (lower = more balanced groups)

The question is: does the consensus partition match or exceed the best single
LLM on these objective metrics?

Output:
  results/analysis/consensus/coherence_per_dataset.csv
  results/analysis/consensus/coherence_summary.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import model_to_slug

from concept_coherence import compute_coherence_ratio, compute_correlation_matrix
from utils import (
    ANALYSIS_DIR,
    CONCEPTS_DIR,
    SEEDS,
    get_all_datasets,
    load_metadata,
)


LLMS = [
    "groq:llama-3.3-70b-versatile",
    "groq:meta-llama/llama-4-scout-17b-16e-instruct",
    "groq:openai/gpt-oss-120b",
    "groq:openai/gpt-oss-20b",
    "groq:qwen/qwen3-32b",
]
LLM_SHORT = {
    "groq:llama-3.3-70b-versatile": "Llama 3.3",
    "groq:meta-llama/llama-4-scout-17b-16e-instruct": "Llama 4",
    "groq:openai/gpt-oss-120b": "GPT-OSS 120B",
    "groq:openai/gpt-oss-20b": "GPT-OSS 20B",
    "groq:qwen/qwen3-32b": "Qwen",
}


def load_partition_labels(
    dataset: str,
    feature_cols: list[str],
    model: str | None,
    seed: int | None,
) -> np.ndarray | None:
    """Return integer cluster labels for a partition, one entry per encoded feature."""
    if model is None:
        # Consensus
        path = CONCEPTS_DIR / dataset / "consensus" / "consensus.json"
    else:
        slug = model_to_slug(model)
        path = CONCEPTS_DIR / dataset / slug / f"seed_{seed}.json"

    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    concepts = data.get("concepts", [])
    if not concepts:
        return None

    labels = np.full(len(feature_cols), -1, dtype=int)
    for c_idx, c in enumerate(concepts):
        for feat in c.get("features", []):
            # Exact match
            if feat in feature_cols:
                labels[feature_cols.index(feat)] = c_idx
                continue
            # Case-insensitive match
            feat_norm = feat.lower().replace(" ", "_")
            for i, fc in enumerate(feature_cols):
                if fc.lower().replace(" ", "_") == feat_norm:
                    labels[i] = c_idx
                    break
            # Prefix match (for one-hot encoded columns)
            for i, fc in enumerate(feature_cols):
                if labels[i] == -1 and fc.startswith(feat + "_"):
                    labels[i] = c_idx
    return labels


def gini(sizes: list[int]) -> float:
    arr = np.array(sizes, dtype=float)
    if arr.sum() == 0:
        return 0.0
    arr = np.sort(arr)
    n = len(arr)
    index = np.arange(1, n + 1)
    return float((2 * (index * arr).sum() - (n + 1) * arr.sum()) / (n * arr.sum()))


def analyse_dataset(dataset: str) -> list[dict]:
    """Compute coherence metrics for consensus + each (LLM, seed) partition."""
    result = compute_correlation_matrix(dataset)
    if result is None:
        return []
    corr, feature_cols = result

    records = []

    # Consensus
    labels = load_partition_labels(dataset, feature_cols, model=None, seed=None)
    if labels is not None and (labels >= 0).sum() >= 2:
        c = compute_coherence_ratio(corr, labels, feature_cols)
        sizes = [int((labels == g).sum()) for g in sorted(set(labels.tolist())) if g >= 0]
        records.append({
            "dataset": dataset,
            "condition": "Consensus",
            "seed": None,
            "k_groups": len(sizes),
            "mean_within": c["mean_within"],
            "mean_cross": c["mean_cross"],
            "ratio": c["ratio"],
            "gini": gini(sizes),
        })

    # Each LLM, each seed
    for model in LLMS:
        for seed in SEEDS:
            labels = load_partition_labels(dataset, feature_cols, model=model, seed=seed)
            if labels is None or (labels >= 0).sum() < 2:
                continue
            c = compute_coherence_ratio(corr, labels, feature_cols)
            sizes = [int((labels == g).sum()) for g in sorted(set(labels.tolist())) if g >= 0]
            records.append({
                "dataset": dataset,
                "condition": LLM_SHORT[model],
                "seed": seed,
                "k_groups": len(sizes),
                "mean_within": c["mean_within"],
                "mean_cross": c["mean_cross"],
                "ratio": c["ratio"],
                "gini": gini(sizes),
            })

    return records


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per condition across datasets (means, for LLMs average over seeds first)."""
    # Coherence ratio is undefined for single-group partitions (mean_cross has no
    # cross-concept pairs). Drop these rows before aggregation; the degenerate
    # cases are reported separately in n_degenerate.
    df_valid = df[df["k_groups"] >= 2]
    rows = []
    for condition in df["condition"].unique():
        sub = df_valid[df_valid["condition"] == condition]
        n_degen = int((df[df["condition"] == condition]["k_groups"] < 2).sum())
        if len(sub) == 0:
            rows.append({
                "condition": condition,
                "mean_ratio": float("nan"),
                "median_ratio": float("nan"),
                "mean_within": float("nan"),
                "mean_cross": float("nan"),
                "mean_gini": float("nan"),
                "mean_k": float("nan"),
                "n_datasets": 0,
                "n_degenerate_seeds": n_degen,
            })
            continue
        agg = sub.groupby("dataset")[["ratio", "mean_within", "mean_cross", "gini", "k_groups"]].mean()
        rows.append({
            "condition": condition,
            "mean_ratio": float(agg["ratio"].mean()),
            "median_ratio": float(agg["ratio"].median()),
            "mean_within": float(agg["mean_within"].mean()),
            "mean_cross": float(agg["mean_cross"].mean()),
            "mean_gini": float(agg["gini"].mean()),
            "mean_k": float(agg["k_groups"].mean()),
            "n_datasets": int(len(agg)),
            "n_degenerate_seeds": n_degen,
        })
    return pd.DataFrame(rows).sort_values("mean_ratio", ascending=False).reset_index(drop=True)


def run():
    datasets = get_all_datasets()
    all_records: list[dict] = []
    for ds in datasets:
        print(f"  {ds}...")
        recs = analyse_dataset(ds)
        all_records.extend(recs)

    if not all_records:
        print("No records; check data availability.")
        return

    df = pd.DataFrame(all_records)

    out_dir = ANALYSIS_DIR / "consensus"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "coherence_per_dataset.csv", index=False)

    summary = summarise(df)
    summary.to_csv(out_dir / "coherence_summary.csv", index=False)

    print("\n" + "=" * 64)
    print("COHERENCE SUMMARY (higher ratio = tighter groups; lower gini = balanced)")
    print("=" * 64)
    for _, row in summary.iterrows():
        print(
            f"  {row['condition']:12s}  ratio={row['mean_ratio']:.3f}  "
            f"within={row['mean_within']:.3f}  cross={row['mean_cross']:.3f}  "
            f"gini={row['mean_gini']:.3f}  meanK={row['mean_k']:.2f}  "
            f"n={int(row['n_datasets'])}"
        )

    # Head-to-head: fraction of datasets where consensus >= best single LLM
    cons = df[df["condition"] == "Consensus"].groupby("dataset")["ratio"].mean()
    single_best = (
        df[df["condition"] != "Consensus"]
        .groupby(["dataset", "condition"])["ratio"]
        .mean()
        .groupby(level=0).max()
    )
    merged = pd.concat([cons.rename("cons"), single_best.rename("best")], axis=1).dropna()
    wins = (merged["cons"] >= merged["best"]).sum()
    total = len(merged)
    print(
        f"\nConsensus ratio >= best single LLM ratio on {wins}/{total} datasets "
        f"({100.0 * wins / max(total,1):.1f}%)"
    )

    # Stability: consensus is by construction seed-invariant. For each LLM,
    # compute mean std of ratio across seeds.
    llm_stab = (
        df[df["condition"] != "Consensus"]
        .groupby(["dataset", "condition"])["ratio"]
        .std()
        .groupby("condition").mean()
    )
    print("\nCross-seed std of coherence ratio per LLM (lower = more stable):")
    for cond, val in llm_stab.items():
        print(f"  {cond:10s}  {val:.3f}")
    print(f"  {'Consensus':10s}  {0.000:.3f}  (seed-invariant by construction)")

    # Rank analysis: per dataset, rank conditions by coherence ratio.
    # Take the MEAN ratio per (dataset, condition) first so each LLM gets one ratio per dataset
    per_cond = df.groupby(["dataset", "condition"])["ratio"].mean().unstack()
    ranks = per_cond.rank(axis=1, ascending=False)  # 1 = best
    avg_rank = ranks.mean().sort_values()
    worst_rank = ranks.max()

    print("\nMean rank across datasets (1 = best; 5 conditions):")
    for cond, val in avg_rank.items():
        print(f"  {cond:10s}  mean_rank={val:.2f}  worst_rank={int(worst_rank[cond])}")

    # Worst-case comparison: on how many datasets does each condition rank last?
    last_rank = (ranks == ranks.max(axis=1).values.reshape(-1, 1)).sum()
    print("\nTimes ranked LAST out of 23 datasets (lower = more robust worst-case):")
    for cond, val in last_rank.items():
        print(f"  {cond:10s}  {int(val)}")

    # Save rank analysis
    per_cond.to_csv(out_dir / "coherence_ratio_wide.csv")
    ranks.to_csv(out_dir / "coherence_ranks.csv")

    print(f"\nWrote {out_dir/'coherence_per_dataset.csv'}")
    print(f"Wrote {out_dir/'coherence_summary.csv'}")


if __name__ == "__main__":
    run()
