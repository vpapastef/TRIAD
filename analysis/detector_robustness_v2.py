#!/usr/bin/env python3
"""Detector-robustness check: triage disagreement under three anomaly scorers.

Re-runs the triage-disagreement pipeline under Isolation Forest, OCSVM and ECOD,
holding the LLM partitions, the aggregation and the per-pair measure identical to
the main analysis, so that only the scoring function varies.

DESIGN NOTES
    Loader. Ground-truth columns are named inconsistently across the benchmark
    collection (`Class`, `label`, `target`), so this script reuses the main
    pipeline's loader (triage_disagreement.py) rather than matching on a fixed set
    of column names. Matching on a fixed set risks leaving the label in the feature
    matrix on any dataset that names it differently. Reusing the loader also
    inherits the one-hot encoding and the feature-name normalisation used elsewhere.

    Explainer. Both arms are run and labelled, so the reported row always matches
    the attribution method named alongside it:
        --explainer native   TreeExplainer for IForest, KernelSHAP for OCSVM/ECOD
        --explainer kernel   KernelSHAP for all three, which varies only the detector

    Metric. Reports both the 1[J < tau_J] indicator used by the headline measure and
    exact set inequality, at the headline TOP_K, so the rates are comparable with the
    main analysis rather than against a different threshold.

    Seeds. OCSVM and ECOD take no random_state, so the five seeds vary only the LLM
    partition in those two conditions. Reported explicitly rather than implied.

    Coverage. --all runs the full dataset list rather than a subset.

Run:  python analysis/detector_robustness_v2.py [--all] [--explainer native|kernel|both]

"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest
from pyod.models.ocsvm import OCSVM
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR, SEEDS, get_all_datasets  # noqa: E402
from triage_disagreement import (  # noqa: E402
    LLMS,
    LLM_SHORT,
    TOP_K,
    aggregate_shap_by_group,
    build_feature_to_group,
    load_concepts,
    load_data,  # handles target/label/Class AND one-hot encoding
)

SUBSET = ["glass", "annthyroid", "wilt"]
TAU_J = 0.5
SHAP_BACKGROUND = 50
KERNEL_NSAMPLES = 100
DETECTORS = ["iforest", "ocsvm", "ecod"]
STOCHASTIC = {"iforest"}  # the only detector that takes random_state


def make_detector(name: str, contamination: float, seed: int):
    if name == "iforest":
        return IForest(contamination=contamination, random_state=seed, n_estimators=100)
    if name == "ocsvm":
        return OCSVM(contamination=contamination, kernel="rbf")
    if name == "ecod":
        return ECOD(contamination=contamination)
    raise ValueError(name)


def explain(det, name: str, X_bg: np.ndarray, X_query: np.ndarray, mode: str) -> np.ndarray:
    """Return per-feature attributions for X_query."""
    if mode == "native" and name == "iforest":
        return np.array(shap.TreeExplainer(det.detector_).shap_values(X_query))
    bg = shap.sample(X_bg, min(SHAP_BACKGROUND, len(X_bg)), random_state=0)
    expl = shap.KernelExplainer(det.decision_function, bg)
    return np.array(expl.shap_values(X_query, nsamples=KERNEL_NSAMPLES, silent=True))


def run_one(dataset: str, detector_name: str, mode: str) -> list[dict]:
    try:
        X, _, feature_cols, encoded_cols, meta = load_data(dataset)
    except Exception as exc:  # noqa: BLE001
        print(f"  skip {dataset}: {exc}")
        return []

    contamination = meta.get("anomaly_ratio", meta.get("outlier_ratio", 0.1))
    if not (0 < contamination < 0.5):
        contamination = 0.1
    X_scaled = StandardScaler().fit_transform(X)

    records: list[dict] = []
    for seed in SEEDS:
        np.random.seed(seed)
        det = make_detector(detector_name, contamination, seed)
        det.fit(X_scaled)
        scores = det.decision_function(X_scaled)
        top_idx = np.argsort(scores)[-TOP_K:]
        try:
            shap_vals = explain(det, detector_name, X_scaled, X_scaled[top_idx], mode)
        except Exception as exc:  # noqa: BLE001
            print(f"  attribution failed: {dataset} seed={seed} det={detector_name}: {exc}")
            continue

        groupings = {}
        for model in LLMS:
            concepts = load_concepts(dataset, seed, model)
            if concepts is None:
                continue
            f2g = build_feature_to_group(concepts, feature_cols)
            if len(f2g) < 0.8 * len(feature_cols):
                continue
            groupings[model] = (concepts, f2g)
        if len(groupings) < 2:
            continue

        for ai, orig_idx in enumerate(top_idx):
            sv = shap_vals[ai]
            tops = {}
            for m, (concepts, f2g) in groupings.items():
                top_g, _ = aggregate_shap_by_group(
                    sv, encoded_cols, feature_cols, f2g, len(concepts))
                tops[m] = {f for f, g in f2g.items() if g == top_g}

            for m1, m2 in combinations(tops.keys(), 2):
                a, b = tops[m1], tops[m2]
                inter, union = a & b, a | b
                j = 0.0 if (not a or not b) else len(inter) / len(union)
                records.append(dict(
                    dataset=dataset, detector=detector_name, explainer=mode, seed=seed,
                    anomaly_idx=int(orig_idx), llm1=LLM_SHORT[m1], llm2=LLM_SHORT[m2],
                    n_llms_available=len(groupings),
                    exact_set_inequality=bool(a != b),      # v1's metric
                    feature_disagreement=bool(j < TAU_J),   # the headline metric
                    jaccard=j))
    return records


def summarize(df: pd.DataFrame, out: Path) -> None:
    """Write the three summary CSVs from a records frame.

    Split out of main() so summaries can be regenerated from an existing
    records.csv without re-running the detectors (--summarize-only).
    """
    datasets = sorted(df.dataset.unique())
    modes = sorted(df.explainer.unique())

    print("\n" + "=" * 78)
    print(f"DETECTOR ROBUSTNESS v2   ({len(datasets)} datasets, label column dropped)")
    print("=" * 78)

    # pooled over pair-records: this is how Table 2 was computed (record-weighted,
    # so datasets with fewer valid models contribute fewer rows)
    pooled = (df.groupby(["explainer", "detector"])
                .agg(feat_disagree_pooled=("feature_disagreement", "mean"),
                     exact_ineq_pooled=("exact_set_inequality", "mean"),
                     mean_jaccard=("jaccard", "mean"),
                     n_records=("jaccard", "size")).reset_index())
    print("\nPOOLED over pair-records (Table 2's estimator):")
    print(pooled.round(4).to_string(index=False))

    # dataset-balanced: every dataset counts once, which is what the prose implies
    macro = (df.groupby(["explainer", "detector", "dataset"])["feature_disagreement"].mean()
               .groupby(level=[0, 1]).mean().reset_index(name="feat_disagree_macro"))
    print("\nDATASET-BALANCED (each dataset weighted equally):")
    print(macro.round(4).to_string(index=False))

    per_ds = (df.groupby(["explainer", "detector", "dataset"])
                .agg(feat_disagree=("feature_disagreement", "mean"),
                     exact_ineq=("exact_set_inequality", "mean"),
                     mean_jaccard=("jaccard", "mean"),
                     n_records=("jaccard", "size")).reset_index())
    print("\nPER DATASET:")
    print(per_ds.round(3).to_string(index=False))

    if len(modes) == 2:
        print("\n" + "-" * 78)
        print("EXPLAINER SENSITIVITY (IForest only: TreeExplainer vs KernelSHAP)")
        print("-" * 78)
        ifo = pooled[pooled.detector == "iforest"].set_index("explainer")
        if {"native", "kernel"} <= set(ifo.index):
            dn = ifo.loc["native", "feat_disagree_pooled"]
            dk = ifo.loc["kernel", "feat_disagree_pooled"]
            print(f"  TreeExplainer {dn:.1%}   KernelSHAP {dk:.1%}   "
                  f"gap {abs(dn-dk)*100:.1f} pp")
            print("  -> report whichever you describe, and say which one Table 2 uses.")

    print("\nNOTE: OCSVM and ECOD take no random_state, so the five seeds produce five")
    print("      identical detectors in those conditions; only the LLM partitions and")
    print("      the IForest fit vary with seed. State this in the caption.")

    pooled.to_csv(out / "summary_pooled.csv", index=False)
    macro.to_csv(out / "summary_macro.csv", index=False)
    per_ds.to_csv(out / "summary_per_dataset.csv", index=False)
    print(f"\nsaved -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="run all 23 datasets")
    ap.add_argument("--explainer", choices=["native", "kernel", "both"], default="both")
    ap.add_argument("--summarize-only", action="store_true",
                    help="rebuild the summary CSVs from an existing records.csv")
    args = ap.parse_args()

    out = ANALYSIS_DIR / "detector_robustness_v2"
    if args.summarize_only:
        summarize(pd.read_csv(out / "records.csv"), out)
        return

    datasets = get_all_datasets() if args.all else SUBSET
    modes = ["native", "kernel"] if args.explainer == "both" else [args.explainer]

    all_records: list[dict] = []
    for mode in modes:
        for ds in datasets:
            for det in DETECTORS:
                print(f"[{mode}] {ds} / {det} ...")
                all_records.extend(run_one(ds, det, mode))

    df = pd.DataFrame(all_records)
    if df.empty:
        raise SystemExit("no records produced")

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "records.csv", index=False)

    summarize(df, out)


if __name__ == "__main__":
    main()
