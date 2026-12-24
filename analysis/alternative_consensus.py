#!/usr/bin/env python3
"""Alternative consensus aggregation methods.

The main consensus uses evidence-accumulation co-occurrence + average-
linkage agglomerative clustering with equal weight per (LLM, seed) partition.
This script evaluates two principled alternatives:

(a) Coherence-weighted consensus. Weight each LLM's contributing partitions by
    that LLM's per-dataset coherence ratio. Higher-coherence LLMs contribute
    more to the co-occurrence matrix.

(b) Condorcet pick. Choose the single (LLM, seed) partition that has the
    highest mean pairwise ARI with all other partitions for that dataset.
    No averaging; pick the median-of-the-pool.

Reports coherence ratio per dataset for each method and compares to equal-
weight consensus and the best single LLM.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def model_to_slug(model: str) -> str:
    if ":" not in model:
        model = f"gemini:{model}"
    return model.replace(":", "_").replace("/", "_")


from utils import (  # noqa: E402
    ANALYSIS_DIR,
    CONCEPTS_DIR,
    DATASETS_DIR,
    SEEDS,
    get_all_datasets,
)
from concept_coherence import (  # noqa: E402
    compute_coherence_ratio,
    compute_correlation_matrix,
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


def load_partition(dataset: str, seed: int, model: str, feature_cols: list[str]):
    slug = model_to_slug(model)
    p = CONCEPTS_DIR / dataset / slug / f"seed_{seed}.json"
    if not p.exists():
        return None
    with open(p) as f:
        d = json.load(f)
    concepts = d.get("concepts", [])
    f2g = {}
    for i, c in enumerate(concepts):
        for fname in c.get("features", []):
            if fname in feature_cols:
                f2g[fname] = i
    if len(f2g) < 0.8 * len(feature_cols):
        return None
    labels = np.array([f2g.get(f, -1) for f in feature_cols])
    return labels, concepts


def cooccurrence_matrix(partitions: list[np.ndarray], weights: np.ndarray | None = None) -> np.ndarray:
    """Co-occurrence: C[i,j] = weighted fraction of partitions where features i,j are in same group."""
    n = partitions[0].shape[0]
    C = np.zeros((n, n))
    if weights is None:
        weights = np.ones(len(partitions))
    weights = weights / weights.sum()
    for w, lab in zip(weights, partitions):
        for i in range(n):
            for j in range(n):
                if lab[i] >= 0 and lab[j] >= 0 and lab[i] == lab[j]:
                    C[i, j] += w
    return C


def consensus_from_cooccurrence(C: np.ndarray, k_target: int) -> np.ndarray:
    D = 1 - C
    np.fill_diagonal(D, 0.0)
    # Symmetrise & ensure nonneg
    D = (D + D.T) / 2
    D = np.clip(D, 0, 1)
    if D.shape[0] < 2:
        return np.zeros(D.shape[0], dtype=int)
    cond = squareform(D, checks=False)
    Z = linkage(cond, method="average")
    labels = fcluster(Z, t=max(2, k_target), criterion="maxclust")
    return labels - 1  # zero-indexed


def load_features(dataset: str):
    df = pd.read_csv(DATASETS_DIR / dataset / "data.csv")
    label_col = "Class" if "Class" in df.columns else "label"
    if label_col in df.columns:
        df = df.drop(columns=[label_col])
    return df


def coherence_for_labels(corr: np.ndarray, labels: np.ndarray, feature_cols: list[str]) -> float:
    valid = labels >= 0
    if valid.sum() < 2 or len(set(labels[valid])) < 2:
        return float("nan")
    sub_labels = labels[valid]
    sub_corr = corr[np.ix_(valid, valid)]
    out = compute_coherence_ratio(sub_corr, sub_labels, [feature_cols[i] for i in np.where(valid)[0]])
    return out["ratio"]


def main():
    out_dir = Path(ANALYSIS_DIR) / "alternative_consensus"
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = get_all_datasets()
    rows = []

    for ds in datasets:
        cm = compute_correlation_matrix(ds)
        if cm is None:
            continue
        corr, feature_cols = cm

        # Collect partitions and per-LLM coherence
        partitions = []
        per_partition_llm = []
        per_partition_coherence = []
        per_llm_coherences = {LLM_SHORT[m]: [] for m in LLMS}

        for model in LLMS:
            for seed in SEEDS:
                p = load_partition(ds, seed, model, feature_cols)
                if p is None:
                    continue
                labels, _ = p
                c = coherence_for_labels(corr, labels, feature_cols)
                if not np.isfinite(c):
                    continue
                partitions.append(labels)
                per_partition_llm.append(model)
                per_partition_coherence.append(c)
                per_llm_coherences[LLM_SHORT[model]].append(c)

        if len(partitions) < 4:
            continue

        # Determine k_target as the median k across contributing partitions
        ks = [len(set(l[l >= 0])) for l in partitions]
        k_target = int(np.median(ks))

        # (a) Equal-weight consensus
        C_eq = cooccurrence_matrix(partitions)
        L_eq = consensus_from_cooccurrence(C_eq, k_target)
        c_eq = coherence_for_labels(corr, L_eq, feature_cols)

        # (b) Coherence-weighted consensus
        weights = np.array(per_partition_coherence)
        C_w = cooccurrence_matrix(partitions, weights)
        L_w = consensus_from_cooccurrence(C_w, k_target)
        c_w = coherence_for_labels(corr, L_w, feature_cols)

        # (c) Condorcet pick: partition with max mean pairwise ARI to others
        n_p = len(partitions)
        ari_mat = np.zeros((n_p, n_p))
        for i in range(n_p):
            for j in range(i + 1, n_p):
                a = adjusted_rand_score(partitions[i], partitions[j])
                ari_mat[i, j] = a
                ari_mat[j, i] = a
        mean_ari = ari_mat.mean(axis=1)
        cdt_idx = int(np.argmax(mean_ari))
        L_cdt = partitions[cdt_idx]
        c_cdt = coherence_for_labels(corr, L_cdt, feature_cols)
        cdt_origin = LLM_SHORT[per_partition_llm[cdt_idx]]

        # (d) Best single LLM by mean per-dataset coherence
        best_single_llm = None
        best_single_coh = -np.inf
        for k, vs in per_llm_coherences.items():
            if vs and np.mean(vs) > best_single_coh:
                best_single_coh = float(np.mean(vs))
                best_single_llm = k

        rows.append({
            "dataset": ds,
            "n_partitions": n_p,
            "k_target": k_target,
            "equal_weight_consensus": c_eq,
            "coherence_weighted_consensus": c_w,
            "condorcet_pick": c_cdt,
            "condorcet_origin": cdt_origin,
            "best_single_llm_mean_coh": best_single_coh,
            "best_single_llm": best_single_llm,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_dataset.csv", index=False)

    # Summary across datasets
    summary = df[[
        "equal_weight_consensus",
        "coherence_weighted_consensus",
        "condorcet_pick",
        "best_single_llm_mean_coh",
    ]].mean()
    print("=== ALTERNATIVE CONSENSUS METHODS ===")
    print()
    print(f"Mean coherence ratio across {len(df)} datasets:")
    print(summary.round(3).to_string())
    print()
    pd.DataFrame({"method": summary.index, "mean_coherence": summary.values}).to_csv(
        out_dir / "summary.csv", index=False
    )


if __name__ == "__main__":
    main()
