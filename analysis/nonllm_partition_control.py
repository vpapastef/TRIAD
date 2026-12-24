#!/usr/bin/env python3
"""Non-LLM partition controls: the cheapest baseline the paper does not run.

THE RAZOR THIS ANSWERS
-------------------------------------------------------------------------------
The paper's only null models are two size-matched RANDOM baselines (main.tex:401,
97.5% and 99.6%), which it concedes are "near-saturated". Random partitions are
not the relevant alternative. The relevant alternative is a *plausible non-LLM
partitioner*, because that separates two very different claims:

    "FOUNDATION-MODEL choice reroutes analyst triage"        (the paper's claim)
    "PARTITION choice reroutes analyst triage, and an LLM is
     just one way to pick a partition"                        (the cheap reading)

If two non-LLM partitioners of the same feature set churn the top concept at a
comparable rate, the phenomenon belongs to the grouping step, not to foundation
models, and the contribution has to be restated.

SECOND, SHARPER POINT -- THE QUALITY METRIC MAY BE SELF-DEFEATING
    RQ4's quality axis is the coherence ratio: mean |Spearman| within concepts
    over mean |Spearman| across concepts (concept_coherence.py:47-71). A
    correlation-clustering partitioner OPTIMISES that quantity directly, so it
    should top the table by construction. If it does, the coherence ratio cannot
    separate a foundation model from a trivial clusterer, and RQ4's "consensus
    does not improve quality" is a statement about a metric that no LLM was ever
    going to win. Better to discover that here than in review.

CONTROLS (all k-matched to the LLM panel's median concept count per dataset)
    corr_avg / corr_complete  agglomerative clustering on 1 - |Spearman|
                           (average and complete linkage; NOT Ward; see build_control)
    name_tfidf             agglomerative on char-ngram TF-IDF of the feature
                           NAMES only: the same input the LLM gets, no semantics
    random_matched         uniform k-matched partition (the paper's own null)

Run:  python analysis/nonllm_partition_control.py [--no-churn]
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from pyod.models.iforest import IForest
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR, SEEDS, get_all_datasets  # noqa: E402
from concept_coherence import compute_coherence_ratio, compute_correlation_matrix  # noqa: E402
from triage_disagreement import (  # noqa: E402
    LLMS,
    LLM_SHORT,
    TOP_K,
    aggregate_shap_by_group,
    build_feature_to_group,
    load_concepts,
    load_data,
)

TAU_J = 0.5
CONTROLS = ["corr_avg", "corr_complete", "name_tfidf", "random_matched"]


def median_llm_k(dataset: str) -> int | None:
    """Concept count to match: median k over the dataset's valid LLM partitions
    (the same rule the consensus construction uses, main.tex:296)."""
    ks = []
    for seed in SEEDS:
        for model in LLMS:
            c = load_concepts(dataset, seed, model)
            if c:
                ks.append(len(c))
    if not ks:
        return None
    return max(2, int(np.median(ks)))


def cluster_from_distance(dist: np.ndarray, k: int, method: str) -> np.ndarray:
    n = dist.shape[0]
    if n <= k:
        return np.arange(n)
    np.fill_diagonal(dist, 0.0)
    dist = np.clip((dist + dist.T) / 2.0, 0, None)
    Z = linkage(squareform(dist, checks=False), method=method)
    return fcluster(Z, t=k, criterion="maxclust") - 1


def build_control(name: str, k: int, corr: np.ndarray, feature_names: list[str],
                  rng: np.random.Generator) -> np.ndarray:
    n = len(feature_names)
    if name == "corr_avg":
        return cluster_from_distance(1.0 - np.abs(corr), k, "average")
    if name == "corr_complete":
        # NB: complete linkage, not Ward. Ward requires Euclidean coordinates and is
        # not valid on a precomputed correlation distance, so complete linkage is used.
        return cluster_from_distance(1.0 - np.abs(corr), k, "complete")
    if name == "name_tfidf":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        M = vec.fit_transform(feature_names).toarray()
        norm = np.linalg.norm(M, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        M = M / norm
        return cluster_from_distance(1.0 - (M @ M.T), k, "average")
    if name == "random_matched":
        # k groups, each with >= 2 features, matching the prompt constraint
        labels = np.full(n, -1)
        idx = rng.permutation(n)
        for g in range(k):
            labels[idx[2 * g:2 * g + 2]] = g
        rest = idx[2 * k:]
        for i in rest:
            labels[i] = rng.integers(0, k)
        return labels
    raise ValueError(name)


def coherence_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for ds in get_all_datasets():
        res = compute_correlation_matrix(ds)
        k = median_llm_k(ds)
        if res is None or k is None:
            continue
        corr, feature_cols = res
        if len(feature_cols) < 4:
            continue
        for ctl in CONTROLS:
            try:
                labels = build_control(ctl, k, corr, feature_cols, rng)
            except Exception as exc:  # noqa: BLE001
                print(f"  {ds}/{ctl} failed: {exc}")
                continue
            if len(set(labels[labels >= 0])) < 2:
                continue
            c = compute_coherence_ratio(corr, labels, feature_cols)
            _sizes = np.bincount(labels[labels >= 0])
            _sizes = _sizes[_sizes > 0]
            rows.append(dict(dataset=ds, condition=ctl, k_groups=len(set(labels)),
                             ratio=c["ratio"], mean_within=c["mean_within"],
                             mean_cross=c["mean_cross"],
                             balance=float(_sizes.min() / _sizes.max())))
    return pd.DataFrame(rows)


def llm_balance_table() -> pd.DataFrame:
    """Balance (smallest/largest concept) of the foundation-model partitions,
    the same definition applied to the controls in coherence_table()."""
    rows = []
    for ds in get_all_datasets():
        for model in LLMS:
            for seed in SEEDS:
                concepts = load_concepts(ds, seed, model)
                if not concepts:
                    continue
                sizes = [len(c.get("features", [])) for c in concepts]
                sizes = [x for x in sizes if x > 0]
                if len(sizes) < 2:
                    continue
                rows.append(dict(dataset=ds, model=model, seed=seed,
                                 balance=min(sizes) / max(sizes)))
    return pd.DataFrame(rows)


def churn_table() -> pd.DataFrame:
    """Top-concept disagreement between partitioners, on the paper's own
    anomalies and fixed attributions. Restricted to datasets with no one-hot
    expansion so the control partitions and the LLM partitions live on exactly
    the same feature index."""
    rng = np.random.default_rng(0)
    records = []
    for ds in get_all_datasets():
        try:
            X, _, feature_cols, encoded_cols, meta = load_data(ds)
        except Exception:  # noqa: BLE001
            continue
        if list(encoded_cols) != list(feature_cols):
            print(f"  skip churn on {ds}: one-hot expansion ({len(feature_cols)} -> "
                  f"{len(encoded_cols)} cols)")
            continue
        res = compute_correlation_matrix(ds)
        k = median_llm_k(ds)
        if res is None or k is None:
            print(f"  skip churn on {ds}: no correlation matrix or no median LLM k")
            continue
        corr, corr_cols = res
        if list(corr_cols) != list(feature_cols):
            n_const = len(feature_cols) - len(corr_cols)
            print(f"  skip churn on {ds}: {n_const} constant feature(s), correlation undefined")
            continue

        controls = {}
        for ctl in CONTROLS:
            try:
                lab = build_control(ctl, k, corr, feature_cols, rng)
            except Exception:  # noqa: BLE001
                continue
            f2g = {f: int(g) for f, g in zip(feature_cols, lab) if g >= 0}
            if len(set(f2g.values())) >= 2:
                controls[ctl] = (f2g, len(set(f2g.values())))

        contamination = meta.get("anomaly_ratio", meta.get("outlier_ratio", 0.1))
        if not (0 < contamination < 0.5):
            contamination = 0.1

        for seed in SEEDS:
            np.random.seed(seed)
            Xs = StandardScaler().fit_transform(X)
            det = IForest(contamination=contamination, random_state=seed, n_estimators=100)
            det.fit(Xs)
            top_idx = np.argsort(det.decision_function(Xs))[-TOP_K:]
            try:
                sv = shap.TreeExplainer(det.detector_).shap_values(Xs[top_idx])
            except Exception:  # noqa: BLE001
                continue

            parts = dict(controls)
            for m in LLMS:
                c = load_concepts(ds, seed, m)
                if not c:
                    continue
                f2g = build_feature_to_group(c, feature_cols)
                if len(f2g) < 0.8 * len(feature_cols):
                    continue
                parts[LLM_SHORT[m]] = (f2g, len(c))

            for ai in range(len(top_idx)):
                row = sv[ai]
                tops = {}
                for name, (f2g, ng) in parts.items():
                    g, _ = aggregate_shap_by_group(row, encoded_cols, feature_cols, f2g, ng)
                    tops[name] = {f for f, gg in f2g.items() if gg == g}
                for a, b in combinations(sorted(tops), 2):
                    fa, fb = tops[a], tops[b]
                    j = 0.0 if (not fa or not fb) else len(fa & fb) / len(fa | fb)
                    kind = ("llm_vs_llm" if a in LLM_SHORT.values() and b in LLM_SHORT.values()
                            else "control_vs_control" if a in CONTROLS and b in CONTROLS
                            else "llm_vs_control")
                    records.append(dict(dataset=ds, seed=seed, a=a, b=b, kind=kind,
                                        jaccard=j, disagree=bool(j < TAU_J)))
    return pd.DataFrame(records)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-churn", action="store_true", help="coherence table only")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    out = ANALYSIS_DIR / "nonllm_partition_control"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("NON-LLM PARTITION CONTROLS")
    print("=" * 78)

    coh = coherence_table(rng)
    coh.to_csv(out / "coherence_per_dataset.csv", index=False)
    summary = (coh.groupby("condition")
                 .agg(mean_ratio=("ratio", "mean"), median_ratio=("ratio", "median"),
                      n_datasets=("ratio", "size")).sort_values("mean_ratio", ascending=False))
    print("\nCOHERENCE RATIO of non-LLM controls (compare against the paper's Table 1:")
    print("Qwen 1.621, Llama 4 1.617, GPT-OSS 120B 1.580, Llama 3.3 1.577,")
    print("GPT-OSS 20B 1.564, Consensus 1.557 -- but see coherence_paired.py, those")
    print("means are computed over different dataset subsets):")
    print(summary.round(3).to_string())
    summary.to_csv(out / "coherence_summary.csv")

    bal_ctl = coh.groupby("condition")["balance"].mean()
    llm_bal = llm_balance_table()
    bal_llm = llm_bal.groupby("dataset")["balance"].mean().mean() if not llm_bal.empty else float("nan")
    bal = pd.concat([bal_ctl, pd.Series({"foundation_models": bal_llm})]).rename("mean_balance")
    bal.to_csv(out / "balance_summary.csv")
    print("\nBALANCE (mean ratio of smallest to largest concept):")
    print(bal.round(3).to_string())
    if len(summary) and summary["mean_ratio"].iloc[0] > 1.621:
        print("\n  !! a non-LLM clusterer tops every LLM on the paper's own quality metric.")
        print("     That is a metric-validity finding: the coherence ratio rewards")
        print("     correlation structure, which is what corr_* optimises. RQ4's quality")
        print("     axis needs a second, non-correlational measure or an explicit caveat.")

    if not args.no_churn:
        churn = churn_table()
        if not churn.empty:
            churn.to_csv(out / "churn_records.csv", index=False)
            by_kind = churn.groupby("kind")["disagree"].agg(["mean", "size"])
            print("\nTOP-CONCEPT DISAGREEMENT by partitioner pair type:")
            print(by_kind.round(4).to_string())
            by_kind.to_csv(out / "churn_by_kind.csv")

    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
