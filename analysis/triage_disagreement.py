#!/usr/bin/env python3
"""
Triage Disagreement Analysis.

For each anomaly flagged by Isolation Forest, aggregate SHAP values by each
foundation model's feature grouping and identify the top-contributing group.
Measures how often different FMs would direct the analyst to investigate
different subsystems for the same anomaly.

Output:
  - Per-dataset triage disagreement rate
  - Overall triage disagreement rate
  - Qualitative examples of disagreement (top anomalies)
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import model_to_slug

from utils import (
    CONCEPTS_DIR,
    DATASETS_DIR,
    SEEDS,
    get_all_datasets,
    load_metadata,
    setup_matplotlib,
    save_figure,
    save_latex_table,
    ANALYSIS_DIR,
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

TOP_K = 10  # Top-K anomalies per dataset/seed to analyze


def load_data(dataset: str):
    """Load preprocessed dataset and feature names."""
    data_file = DATASETS_DIR / dataset / "data.csv"
    meta_file = DATASETS_DIR / dataset / "metadata.json"

    with open(meta_file) as f:
        meta = json.load(f)

    feature_names = meta["feature_names"]
    df = pd.read_csv(data_file)

    # Extract features and labels
    label_col = "target" if "target" in df.columns else ("label" if "label" in df.columns else None)
    feature_cols = [c for c in df.columns if c != label_col]

    # Handle categorical features via one-hot encoding, keeping original column names
    X_df = df[feature_cols].copy()
    categorical_cols = X_df.select_dtypes(include=["object", "category"]).columns.tolist()
    if categorical_cols:
        X_df = pd.get_dummies(X_df, columns=categorical_cols, drop_first=False)

    X = X_df.values.astype(float)
    # Impute NaNs with column means (simple imputation for AD context)
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X = X.copy()
        for j in range(X.shape[1]):
            X[nan_mask[:, j], j] = col_means[j]

    y = df[label_col].values if label_col else None

    # Use ORIGINAL feature names for grouping (one-hot columns map back to parent)
    # But for SHAP/IForest, use encoded columns
    return X, y, feature_cols, X_df.columns.tolist(), meta


def load_concepts(dataset: str, seed: int, model: str) -> list[dict] | None:
    """Load concept JSON. Returns None if not found."""
    slug = model_to_slug(model)
    path = CONCEPTS_DIR / dataset / slug / f"seed_{seed}.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return data.get("concepts", [])


def build_feature_to_group(concepts: list[dict], feature_names: list[str]) -> dict[str, int]:
    """Return feature_name -> group_index mapping, handling name variations."""
    f2g = {}
    f_lower = {f.lower().replace(" ", "_"): f for f in feature_names}

    for i, concept in enumerate(concepts):
        for feat in concept.get("features", []):
            if feat in feature_names:
                f2g[feat] = i
            else:
                key = feat.lower().replace(" ", "_")
                if key in f_lower:
                    f2g[f_lower[key]] = i
    return f2g


def aggregate_shap_by_group(
    shap_vals: np.ndarray,
    encoded_cols: list[str],
    original_cols: list[str],
    feature_to_group: dict[str, int],
    n_groups: int,
) -> tuple[int, np.ndarray]:
    """Aggregate |SHAP| by group.

    SHAP values are indexed by encoded_cols (after one-hot encoding).
    Feature groups are defined over original_cols.
    Map each encoded column back to its parent original column for aggregation.
    """
    group_sums = np.zeros(n_groups)
    original_set = set(original_cols)

    for j, enc_col in enumerate(encoded_cols):
        # Find parent original column
        if enc_col in original_set:
            parent = enc_col
        else:
            # One-hot column like "job_management": find longest matching prefix
            parent = None
            for orig in original_cols:
                if enc_col.startswith(orig + "_"):
                    if parent is None or len(orig) > len(parent):
                        parent = orig
            if parent is None:
                continue

        g = feature_to_group.get(parent)
        if g is not None:
            group_sums[g] += abs(shap_vals[j])

    total = group_sums.sum()
    if total == 0:
        return 0, group_sums
    fractions = group_sums / total
    return int(np.argmax(fractions)), fractions


def analyze_dataset(dataset: str) -> list[dict]:
    """Analyze triage disagreement for one dataset."""
    try:
        X, y, feature_cols, encoded_cols, meta = load_data(dataset)
    except Exception as e:
        print(f"  Skipping {dataset}: {e}")
        return []

    records = []

    for seed in SEEDS:
        # Train IForest once per seed
        np.random.seed(seed)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        contamination = meta.get("anomaly_ratio", meta.get("outlier_ratio", 0.1))
        if contamination <= 0 or contamination >= 0.5:
            contamination = 0.1

        iforest = IForest(contamination=contamination, random_state=seed, n_estimators=100)
        iforest.fit(X_scaled)
        scores = iforest.decision_function(X_scaled)

        # Top-K anomalies by score
        top_k_idx = np.argsort(scores)[-TOP_K:]

        # SHAP values for top anomalies
        try:
            explainer = shap.TreeExplainer(iforest.detector_)
            shap_values = explainer.shap_values(X_scaled[top_k_idx])
        except Exception as e:
            print(f"  SHAP failed for {dataset} seed {seed}: {e}")
            continue

        # Load concepts from each LLM
        llm_groupings = {}
        for model in LLMS:
            concepts = load_concepts(dataset, seed, model)
            if concepts is None:
                continue
            f2g = build_feature_to_group(concepts, feature_cols)
            if len(f2g) < len(feature_cols) * 0.8:
                continue
            llm_groupings[model] = (concepts, f2g)

        if len(llm_groupings) < 2:
            continue

        # For each anomaly, compute per-LLM top group and compare
        for anomaly_idx, orig_idx in enumerate(top_k_idx):
            shap_row = shap_values[anomaly_idx]

            # Get top group for each LLM
            per_llm_top = {}
            per_llm_fractions = {}
            per_llm_group_names = {}
            per_llm_top_features = {}
            for model, (concepts, f2g) in llm_groupings.items():
                top_g, fractions = aggregate_shap_by_group(
                    shap_row, encoded_cols, feature_cols, f2g, len(concepts)
                )
                per_llm_top[model] = top_g
                per_llm_fractions[model] = fractions
                per_llm_group_names[model] = concepts[top_g].get("name", f"Group {top_g}")
                # Extract feature set of the top group
                top_features = set()
                for feat, g in f2g.items():
                    if g == top_g:
                        top_features.add(feat)
                per_llm_top_features[model] = top_features

            models_seen = list(per_llm_top.keys())

            # Disagreement by NAME (loose: two groups with same name considered equal)
            name_disagree = False
            for m1, m2 in combinations(models_seen, 2):
                if per_llm_group_names[m1].lower().replace(" ", "_") != per_llm_group_names[m2].lower().replace(" ", "_"):
                    name_disagree = True
                    break

            # Disagreement by FEATURE OVERLAP (strict: measures if analyst would
            # actually investigate different features). Use pairwise Jaccard.
            # Consider disagreement if any pair has Jaccard < 0.5 (more different than similar)
            pairwise_jaccards = []
            feature_disagree = False
            for m1, m2 in combinations(models_seen, 2):
                s1, s2 = per_llm_top_features[m1], per_llm_top_features[m2]
                if not s1 or not s2:
                    jaccard = 0.0
                else:
                    jaccard = len(s1 & s2) / len(s1 | s2)
                pairwise_jaccards.append(jaccard)
                if jaccard < 0.5:
                    feature_disagree = True

            mean_jaccard = float(np.mean(pairwise_jaccards)) if pairwise_jaccards else 0.0

            records.append({
                "dataset": dataset,
                "seed": seed,
                "anomaly_idx": int(orig_idx),
                "anomaly_rank": TOP_K - anomaly_idx,
                "n_llms_available": len(models_seen),
                "name_disagreement": name_disagree,
                "feature_disagreement": feature_disagree,
                "mean_pairwise_jaccard": mean_jaccard,
                **{f"top_group_{LLM_SHORT[m]}": per_llm_group_names[m] for m in per_llm_top},
                **{f"top_frac_{LLM_SHORT[m]}": float(per_llm_fractions[m][per_llm_top[m]])
                   for m in per_llm_top},
            })

    return records


def run_analysis():
    setup_matplotlib()

    datasets = get_all_datasets()
    print(f"Analyzing triage disagreement on {len(datasets)} datasets")

    all_records = []
    for ds in datasets:
        print(f"  {ds}...")
        recs = analyze_dataset(ds)
        all_records.extend(recs)

    if not all_records:
        print("No records. Check that concepts and datasets are available.")
        return

    df = pd.DataFrame(all_records)

    # Subset where all 5 LLMs produced a valid top concept (full panel). The
    # headline rates use the full df; df_full is retained only for the
    # diagnostic console comparison below.
    df_full = df[df["n_llms_available"] == len(LLMS)].copy()

    print("\n" + "=" * 60)
    print("TRIAGE DISAGREEMENT")
    print("=" * 60)
    print(f"Total anomalies analyzed: {len(df)}")
    print(f"With all {len(LLMS)} LLMs: {len(df_full)}")
    print()
    print("DISAGREEMENT BY FEATURE OVERLAP (Jaccard < 0.5 for any LLM pair):")
    if len(df_full) > 0:
        rate = df_full["feature_disagreement"].mean()
        mean_jac = df_full["mean_pairwise_jaccard"].mean()
        print(f"  All 4 LLMs: disagreement={rate:.1%}, mean Jaccard={mean_jac:.3f}")
    rate_any = df["feature_disagreement"].mean()
    mean_jac_any = df["mean_pairwise_jaccard"].mean()
    print(f"  >=2 LLMs:   disagreement={rate_any:.1%}, mean Jaccard={mean_jac_any:.3f}")
    print()
    print("DISAGREEMENT BY GROUP NAME (strict: different names = disagreement):")
    if len(df_full) > 0:
        print(f"  All {len(LLMS)} LLMs: {df_full['name_disagreement'].mean():.1%}")
    print(f"  >=2 LLMs:   {df['name_disagreement'].mean():.1%}")

    # Per-dataset summary
    per_ds = df.groupby("dataset").agg(
        n_anomalies=("anomaly_idx", "count"),
        feature_disagreement_rate=("feature_disagreement", "mean"),
        mean_jaccard=("mean_pairwise_jaccard", "mean"),
        name_disagreement_rate=("name_disagreement", "mean"),
        avg_llms=("n_llms_available", "mean"),
    ).reset_index()
    per_ds = per_ds.sort_values("feature_disagreement_rate", ascending=False)

    print("\n" + "=" * 60)
    print("PER-DATASET DISAGREEMENT (feature-overlap based)")
    print("=" * 60)
    for _, row in per_ds.iterrows():
        print(f"  {row['dataset']:20s} n={int(row['n_anomalies']):3d} "
              f"disagree={row['feature_disagreement_rate']:.1%} "
              f"Jaccard={row['mean_jaccard']:.3f} "
              f"(avg LLMs: {row['avg_llms']:.1f})")

    # Save raw records
    output_dir = ANALYSIS_DIR / "triage_disagreement"
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "records.csv", index=False)
    per_ds.to_csv(output_dir / "per_dataset.csv", index=False)

    # Bar chart: feature-based disagreement
    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = range(len(per_ds))
    ax.barh(y_pos, per_ds["feature_disagreement_rate"], color="coral", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(per_ds["dataset"], fontsize=8)
    ax.set_xlabel("Triage Disagreement Rate (Jaccard < 0.5)")
    ax.set_title(f"Feature-overlap disagreement: how often do LLMs point to meaningfully different feature sets? (Overall: {rate_any:.1%})")
    ax.set_xlim(0, 1.05)
    ax.axvline(x=rate_any, color="black", linestyle="--", alpha=0.5, label=f"Mean={rate_any:.1%}")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "triage_disagreement_per_dataset")

    # Jaccard bar chart: how much do top feature sets overlap?
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    per_ds_jac = per_ds.sort_values("mean_jaccard")
    y_pos = range(len(per_ds_jac))
    ax2.barh(y_pos, per_ds_jac["mean_jaccard"], color="steelblue", edgecolor="black", linewidth=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(per_ds_jac["dataset"], fontsize=8)
    ax2.set_xlabel("Mean Pairwise Jaccard of Top Group Feature Sets")
    ax2.set_title("Feature-set overlap of top groups across LLMs (higher = more agreement)")
    ax2.set_xlim(0, 1.05)
    ax2.axvline(x=mean_jac_any, color="red", linestyle="--", alpha=0.5,
                label=f"Mean={mean_jac_any:.3f}")
    ax2.legend()
    fig2.tight_layout()
    save_figure(fig2, "triage_jaccard_per_dataset")

    print(f"\nResults saved to {output_dir}")
    return df


if __name__ == "__main__":
    run_analysis()
