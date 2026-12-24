#!/usr/bin/env python3
"""
Cross-LLM Concept Agreement Analysis.

For each dataset and seed, compares the concept groupings discovered by different
LLMs using Adjusted Rand Index (ARI). Produces:
  - Per-dataset pairwise ARI matrix (4x4 LLMs)
  - Overall mean ARI across all datasets
  - Heatmap visualization
  - Identification of datasets where LLMs agree/disagree most

Measures how often different LLMs propose the same partition.
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import model_to_slug

from utils import (
    CONCEPTS_DIR,
    SEEDS,
    get_all_datasets,
    load_metadata,
    setup_matplotlib,
    save_figure,
    save_latex_table,
    ANALYSIS_DIR,
    FIGURES_DIR,
    TABLES_DIR,
)


# The 5 open-weight LLMs being compared (Gemini archived as closed-weight)
LLMS = [
    "groq:llama-3.3-70b-versatile",
    "groq:meta-llama/llama-4-scout-17b-16e-instruct",
    "groq:openai/gpt-oss-120b",
    "groq:openai/gpt-oss-20b",
    "groq:qwen/qwen3-32b",
]

LLM_SHORT_NAMES = {
    "groq:llama-3.3-70b-versatile": "Llama 3.3 70B",
    "groq:meta-llama/llama-4-scout-17b-16e-instruct": "Llama 4 Scout",
    "groq:openai/gpt-oss-120b": "GPT-OSS 120B",
    "groq:openai/gpt-oss-20b": "GPT-OSS 20B",
    "groq:qwen/qwen3-32b": "Qwen3 32B",
}


def load_concepts_for_model(dataset: str, seed: int, model: str) -> list[dict] | None:
    """Load concept JSON for a specific dataset/seed/model. Returns None if not found."""
    slug = model_to_slug(model)
    path = CONCEPTS_DIR / dataset / slug / f"seed_{seed}.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return data.get("concepts", [])


def concepts_to_labels(concepts: list[dict], feature_names: list[str]) -> np.ndarray:
    """Convert concept groupings to a label array for ARI computation.

    Each feature gets an integer label corresponding to which concept it belongs to.
    Features not found in any concept get label -1.
    """
    feature_to_label = {}
    for i, concept in enumerate(concepts):
        for feat in concept.get("features", []):
            # Exact match first
            if feat in feature_names:
                feature_to_label[feat] = i
            else:
                # Case-insensitive match
                feat_lower = feat.lower().replace(" ", "_")
                for fn in feature_names:
                    if fn.lower().replace(" ", "_") == feat_lower:
                        feature_to_label[fn] = i
                        break

    labels = np.array([feature_to_label.get(f, -1) for f in feature_names])
    return labels


def compute_pairwise_ari(
    dataset: str,
    seed: int,
    feature_names: list[str],
    models: list[str],
) -> dict[tuple[str, str], float]:
    """Compute ARI between all pairs of LLMs for a given dataset/seed."""
    # Load concepts for each model
    model_labels = {}
    for model in models:
        concepts = load_concepts_for_model(dataset, seed, model)
        if concepts is None:
            continue
        labels = concepts_to_labels(concepts, feature_names)
        # Skip if too many features are unassigned
        if (labels == -1).sum() > len(labels) * 0.2:
            continue
        model_labels[model] = labels

    # Compute pairwise ARI
    ari_scores = {}
    for m1, m2 in combinations(models, 2):
        if m1 in model_labels and m2 in model_labels:
            ari = adjusted_rand_score(model_labels[m1], model_labels[m2])
            ari_scores[(m1, m2)] = ari

    return ari_scores


def run_analysis():
    """Run the full cross-LLM agreement analysis."""
    setup_matplotlib()

    datasets = get_all_datasets()
    n_llms = len(LLMS)

    print(f"Analyzing {len(datasets)} datasets, {len(SEEDS)} seeds, {n_llms} LLMs")
    print(f"LLMs: {[LLM_SHORT_NAMES[m] for m in LLMS]}\n")

    # Collect all pairwise ARI scores
    all_records = []
    per_dataset_records = []

    for ds in datasets:
        meta = load_metadata(ds)
        feature_names = meta["feature_names"]

        ds_aris = []

        for seed in SEEDS:
            ari_scores = compute_pairwise_ari(ds, seed, feature_names, LLMS)

            for (m1, m2), ari in ari_scores.items():
                all_records.append({
                    "dataset": ds,
                    "seed": seed,
                    "model_1": LLM_SHORT_NAMES[m1],
                    "model_2": LLM_SHORT_NAMES[m2],
                    "ari": ari,
                })
                ds_aris.append(ari)

        if ds_aris:
            per_dataset_records.append({
                "dataset": ds,
                "n_features": len(feature_names),
                "mean_ari": np.mean(ds_aris),
                "std_ari": np.std(ds_aris),
                "min_ari": np.min(ds_aris),
                "max_ari": np.max(ds_aris),
                "n_comparisons": len(ds_aris),
            })

    if not all_records:
        print("No pairwise comparisons available yet. Generate concepts for more models first.")
        return

    df = pd.DataFrame(all_records)
    ds_df = pd.DataFrame(per_dataset_records)

    # --- Overall statistics ---
    print("=" * 60)
    print("OVERALL CROSS-LLM AGREEMENT")
    print("=" * 60)
    print(f"Mean ARI: {df['ari'].mean():.3f} +/- {df['ari'].std():.3f}")
    print(f"Median ARI: {df['ari'].median():.3f}")
    print(f"Min ARI: {df['ari'].min():.3f}")
    print(f"Max ARI: {df['ari'].max():.3f}")
    print(f"Total comparisons: {len(df)}")

    # --- Pairwise mean ARI matrix ---
    print("\n" + "=" * 60)
    print("PAIRWISE MEAN ARI (across all datasets and seeds)")
    print("=" * 60)

    short_names = [LLM_SHORT_NAMES[m] for m in LLMS]
    ari_matrix = np.ones((n_llms, n_llms))  # diagonal = 1

    for i, m1 in enumerate(short_names):
        for j, m2 in enumerate(short_names):
            if i == j:
                continue
            pair_df = df[
                ((df["model_1"] == m1) & (df["model_2"] == m2)) |
                ((df["model_1"] == m2) & (df["model_2"] == m1))
            ]
            if not pair_df.empty:
                ari_matrix[i, j] = pair_df["ari"].mean()
            else:
                ari_matrix[i, j] = np.nan

    for i, name in enumerate(short_names):
        vals = [f"{ari_matrix[i, j]:.3f}" if not np.isnan(ari_matrix[i, j]) else "N/A"
                for j in range(n_llms)]
        print(f"  {name:20s}: {' '.join(vals)}")

    # --- Per-dataset summary ---
    print("\n" + "=" * 60)
    print("PER-DATASET AGREEMENT (sorted by mean ARI)")
    print("=" * 60)

    ds_df_sorted = ds_df.sort_values("mean_ari")
    for _, row in ds_df_sorted.iterrows():
        print(f"  {row['dataset']:20s} (d={row['n_features']:3d}): "
              f"ARI={row['mean_ari']:.3f} +/- {row['std_ari']:.3f} "
              f"[{row['min_ari']:.3f}, {row['max_ari']:.3f}]")

    # --- Heatmap ---
    fig, ax = plt.subplots(figsize=(5, 4))
    mask = np.eye(n_llms, dtype=bool)
    masked = np.ma.array(ari_matrix, mask=mask)

    im = ax.imshow(masked, cmap="YlOrRd", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(n_llms))
    ax.set_yticks(range(n_llms))
    ax.set_xticklabels(short_names, rotation=45, ha="right")
    ax.set_yticklabels(short_names)

    for i in range(n_llms):
        for j in range(n_llms):
            if i != j and not np.isnan(ari_matrix[i, j]):
                ax.text(j, i, f"{ari_matrix[i, j]:.2f}",
                        ha="center", va="center", fontsize=10,
                        color="white" if ari_matrix[i, j] > 0.6 else "black")

    fig.colorbar(im, ax=ax, label="Mean ARI", shrink=0.8)
    ax.set_title("Cross-LLM Concept Agreement (Mean ARI)")
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_figure(fig, "cross_llm_agreement_heatmap")

    # --- Per-dataset bar chart ---
    fig2, ax2 = plt.subplots(figsize=(13, 7))
    ds_names = ds_df_sorted["dataset"].values
    y_pos = range(len(ds_names))
    ax2.barh(y_pos, ds_df_sorted["mean_ari"], xerr=ds_df_sorted["std_ari"],
             color="steelblue", alpha=0.8, edgecolor="black", linewidth=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ds_names, fontsize=8)
    ax2.set_xlabel("Mean Pairwise ARI")
    ax2.set_title("Cross-LLM Agreement per Dataset")
    ax2.set_xlim(-0.25, 1.25)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    # Use dataset-level mean (the headline aggregate), not the
    # flat pair-level mean over every (dataset, seed, pair) row.
    overall_ds_mean = float(ds_df["mean_ari"].mean())
    ax2.axvline(x=overall_ds_mean, color="red", linestyle="--", alpha=0.5,
                label=f"Overall mean={overall_ds_mean:.3f}")
    ax2.legend()
    fig2.tight_layout()

    save_figure(fig2, "cross_llm_agreement_per_dataset")

    # --- Save raw data ---
    output_dir = ANALYSIS_DIR / "cross_llm"
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_dir / "pairwise_ari_all.csv", index=False)
    ds_df.to_csv(output_dir / "per_dataset_summary.csv", index=False)

    # Save ARI matrix
    matrix_df = pd.DataFrame(ari_matrix, index=short_names, columns=short_names)
    matrix_df.to_csv(output_dir / "mean_ari_matrix.csv")

    print(f"\nResults saved to {output_dir}")

    # --- LaTeX table ---
    latex = "\\begin{tabular}{l" + "c" * n_llms + "}\n\\toprule\n"
    latex += " & ".join([""] + [f"\\textbf{{{n}}}" for n in short_names]) + " \\\\\n\\midrule\n"
    for i, name in enumerate(short_names):
        vals = []
        for j in range(n_llms):
            if i == j:
                vals.append("1.00")
            elif np.isnan(ari_matrix[i, j]):
                vals.append("--")
            else:
                vals.append(f"{ari_matrix[i, j]:.3f}")
        latex += f"{name} & " + " & ".join(vals) + " \\\\\n"
    latex += "\\bottomrule\n\\end{tabular}"

    save_latex_table(latex, "cross_llm_ari_matrix.tex")


if __name__ == "__main__":
    run_analysis()
