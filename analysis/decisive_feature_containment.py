#!/usr/bin/env python3
"""
Decisive-feature containment among disagreeing top-concept pairs.

Among genuinely-disagreeing pairs (top-concept Jaccard < 0.5), how often is the
single most decisive feature (largest aggregated |SHAP| over original features --
backbone-invariant, since the detector and its attributions are fixed across
foundation models) contained in BOTH disagreeing top concepts, in EITHER, or in
NEITHER. This quantifies whether "disagreement" reroutes the analyst away from
the decisive signal or merely regroups and renames it.
"""

import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from utils import SEEDS, get_all_datasets, ANALYSIS_DIR  # noqa: E402
from triage_disagreement import (  # noqa: E402
    LLMS, TOP_K, load_data, load_concepts,
    build_feature_to_group, aggregate_shap_by_group,
)

TAU_J = 0.5


def _decisive_feature(shap_row, encoded_cols, feature_cols):
    """Original feature with the largest aggregated |SHAP| (sum over its one-hot columns)."""
    agg = defaultdict(float)
    fset = set(feature_cols)
    for j, enc in enumerate(encoded_cols):
        if enc in fset:
            parent = enc
        else:
            parent = None
            for orig in feature_cols:
                if enc.startswith(orig + "_") and (parent is None or len(orig) > len(parent)):
                    parent = orig
            if parent is None:
                continue
        agg[parent] += abs(shap_row[j])
    return max(agg, key=agg.get) if agg else None


def _top_set(shap_row, encoded_cols, feature_cols, concepts, f2g):
    top_g, _ = aggregate_shap_by_group(shap_row, encoded_cols, feature_cols, f2g, len(concepts))
    return {f for f, g in f2g.items() if g == top_g}


def analyze_dataset(dataset: str):
    try:
        X, _, feature_cols, encoded_cols, meta = load_data(dataset)
    except Exception as e:
        print(f"  skip {dataset}: {e}")
        return []
    records = []
    for seed in SEEDS:
        np.random.seed(seed)
        X_scaled = StandardScaler().fit_transform(X)
        contamination = meta.get("anomaly_ratio", meta.get("outlier_ratio", 0.1))
        if contamination <= 0 or contamination >= 0.5:
            contamination = 0.1
        iforest = IForest(contamination=contamination, random_state=seed, n_estimators=100)
        iforest.fit(X_scaled)
        top_k_idx = np.argsort(iforest.decision_function(X_scaled))[-TOP_K:]
        try:
            shap_values = shap.TreeExplainer(iforest.detector_).shap_values(X_scaled[top_k_idx])
        except Exception:
            continue
        parts = {}
        for m in LLMS:
            concepts = load_concepts(dataset, seed, m)
            if concepts is None:
                continue
            f2g = build_feature_to_group(concepts, feature_cols)
            if len(f2g) < len(feature_cols) * 0.8:
                continue
            parts[m] = (concepts, f2g)
        if len(parts) < 2:
            continue
        for ai in range(len(top_k_idx)):
            row = shap_values[ai]
            dfeat = _decisive_feature(row, encoded_cols, feature_cols)
            if dfeat is None:
                continue
            tops = {m: _top_set(row, encoded_cols, feature_cols, *parts[m]) for m in parts}
            for m1, m2 in combinations(list(parts), 2):
                s1, s2 = tops[m1], tops[m2]
                jac = 0.0 if not s1 or not s2 else len(s1 & s2) / len(s1 | s2)
                if jac >= TAU_J:  # only genuinely-disagreeing pairs
                    continue
                in1, in2 = dfeat in s1, dfeat in s2
                records.append(dict(dataset=dataset, both=in1 and in2,
                                    either=in1 or in2, neither=not (in1 or in2)))
    return records


def run_analysis():
    recs = []
    for ds in get_all_datasets():
        recs.extend(analyze_dataset(ds))
    df = pd.DataFrame(recs)
    print("\n" + "=" * 60)
    print("DECISIVE-FEATURE CONTAINMENT (disagreeing pairs, Jaccard < 0.5)")
    print("=" * 60)
    print(f"n disagreeing pairs = {len(df)} across {df['dataset'].nunique()} datasets")
    print("POOLED over pairs:")
    print(f"  BOTH {df['both'].mean():.1%}  EITHER {df['either'].mean():.1%}  NEITHER {df['neither'].mean():.1%}")
    per_ds = df.groupby("dataset")[["both", "either", "neither"]].mean()
    print("DATASET-CLUSTERED (mean of per-dataset means) -- paper's inference unit:")
    print(f"  BOTH {per_ds['both'].mean():.1%}  EITHER {per_ds['either'].mean():.1%}  NEITHER {per_ds['neither'].mean():.1%}")
    out = ANALYSIS_DIR / "decisive_feature_containment"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "records.csv", index=False)
    pd.DataFrame([dict(n=len(df), n_datasets=int(df["dataset"].nunique()),
                       both_pooled=df["both"].mean(), either_pooled=df["either"].mean(),
                       neither_pooled=df["neither"].mean(),
                       both_clustered=per_ds["both"].mean(), either_clustered=per_ds["either"].mean(),
                       neither_clustered=per_ds["neither"].mean())]).to_csv(
        out / "summary.csv", index=False)
    print(f"saved -> {out}")


if __name__ == "__main__":
    run_analysis()
