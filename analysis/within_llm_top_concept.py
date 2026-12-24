#!/usr/bin/env python3
"""
Within-model vs cross-model top-concept disagreement baseline.

Isolates how much of the headline top-concept feature-disagreement is due to
FOUNDATION-MODEL CHOICE versus single-model seed stochasticity. On the SAME
fixed SHAP vector (one Isolation Forest per seed), we compare, with the identical
top-concept -> feature-set -> Jaccard < 0.5 disagreement rule used in
triage_disagreement.py:

  - CROSS-LLM: the five models' partitions for that seed (reproduces the headline).
  - WITHIN-LLM: a single model's partitions across all five seeds, applied to the
    same fixed SHAP (a partition is over feature names, so any seed's partition
    can be scored against any anomaly's attributions).

The gap (cross - within) is the top-concept churn attributable to backbone choice
beyond single-model seed instability.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))            # analysis/ (so 'utils', 'triage_disagreement' resolve)
sys.path.insert(0, str(_HERE.parent))     # repo root
from utils import SEEDS, get_all_datasets, ANALYSIS_DIR  # noqa: E402
from triage_disagreement import (  # noqa: E402
    LLMS,
    LLM_SHORT,
    TOP_K,
    load_data,
    load_concepts,
    build_feature_to_group,
    aggregate_shap_by_group,
)

TAU_J = 0.5


def _top_feature_set(shap_row, encoded_cols, feature_cols, concepts, f2g):
    top_g, _ = aggregate_shap_by_group(
        shap_row, encoded_cols, feature_cols, f2g, len(concepts)
    )
    return {f for f, g in f2g.items() if g == top_g}


def _any_pair_disagree(feature_sets):
    for s1, s2 in combinations(feature_sets, 2):
        jaccard = 0.0 if not s1 or not s2 else len(s1 & s2) / len(s1 | s2)
        if jaccard < TAU_J:
            return True
    return False


def analyze_dataset(dataset: str):
    try:
        X, _, feature_cols, encoded_cols, meta = load_data(dataset)
    except Exception as e:
        print(f"  skip {dataset}: {e}")
        return []

    # All valid (seed, model) partitions for this dataset.
    parts = {}
    for seed in SEEDS:
        for model in LLMS:
            concepts = load_concepts(dataset, seed, model)
            if concepts is None:
                continue
            f2g = build_feature_to_group(concepts, feature_cols)
            if len(f2g) < len(feature_cols) * 0.8:
                continue
            parts[(seed, model)] = (concepts, f2g)

    records = []
    for seed in SEEDS:
        np.random.seed(seed)
        X_scaled = StandardScaler().fit_transform(X)
        contamination = meta.get("anomaly_ratio", meta.get("outlier_ratio", 0.1))
        if contamination <= 0 or contamination >= 0.5:
            contamination = 0.1
        iforest = IForest(contamination=contamination, random_state=seed, n_estimators=100)
        iforest.fit(X_scaled)
        scores = iforest.decision_function(X_scaled)
        top_k_idx = np.argsort(scores)[-TOP_K:]
        try:
            shap_values = shap.TreeExplainer(iforest.detector_).shap_values(X_scaled[top_k_idx])
        except Exception:
            continue

        for ai in range(len(top_k_idx)):
            row = shap_values[ai]
            # CROSS-LLM: five models' partitions for THIS seed, this SHAP.
            cross = [
                _top_feature_set(row, encoded_cols, feature_cols, *parts[(seed, m)])
                for m in LLMS if (seed, m) in parts
            ]
            if len(cross) >= 2:
                records.append(dict(dataset=dataset, kind="cross_llm", model="",
                                    disagree=_any_pair_disagree(cross)))
            # WITHIN-LLM: one model's five seed-partitions, this same SHAP.
            for m in LLMS:
                within = [
                    _top_feature_set(row, encoded_cols, feature_cols, *parts[(s, m)])
                    for s in SEEDS if (s, m) in parts
                ]
                if len(within) >= 2:
                    records.append(dict(dataset=dataset, kind="within_llm", model=LLM_SHORT[m],
                                        disagree=_any_pair_disagree(within)))
    return records


def run_analysis():
    all_records = []
    for ds in get_all_datasets():
        all_records.extend(analyze_dataset(ds))
    df = pd.DataFrame(all_records)

    cross = df[df.kind == "cross_llm"]["disagree"].mean()
    within = df[df.kind == "within_llm"]["disagree"].mean()
    print("\n" + "=" * 60)
    print("WITHIN- vs CROSS-MODEL TOP-CONCEPT DISAGREEMENT")
    print("=" * 60)
    print(f"cross-LLM : {cross:.1%}  (n={int((df.kind=='cross_llm').sum())})")
    print(f"within-LLM: {within:.1%}  (n={int((df.kind=='within_llm').sum())})")
    print(f"backbone-attributable excess: {(cross - within) * 100:.0f} pp")
    print("per-model within-LLM seed self-flip:")
    for m, g in df[df.kind == "within_llm"].groupby("model"):
        print(f"  {m:14s} {g['disagree'].mean():.1%}")

    out = ANALYSIS_DIR / "within_llm_top_concept"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "records.csv", index=False)
    pd.DataFrame([dict(cross_llm=cross, within_llm=within, excess_pp=(cross - within) * 100)]).to_csv(
        out / "summary.csv", index=False
    )
    print(f"saved -> {out}")
    return df


if __name__ == "__main__":
    run_analysis()
