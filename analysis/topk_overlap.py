#!/usr/bin/env python3
"""Top-k concept overlap and backbone-pair migration rates.

TOP-K. The triage signal is the argmax concept. An analyst who reads the two or three
highest-scoring subsystems rather than only the first has more room to agree. For each
anomaly and backbone we rank concepts by summed |attribution| and take the union of the
features in the k highest, then measure the same Jaccard-against-tau_J disagreement at
k = 1, 2, 3. k = 1 reproduces the headline measure.

MIGRATION PAIRS. Disagreement is broken down by which two backbones are compared, so a
practitioner can see whether the churn is spread across the panel or concentrated in
particular swaps.

Output: results/analysis/topk_overlap/
"""
from __future__ import annotations

import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR, SEEDS, get_all_datasets  # noqa: E402
from triage_disagreement import (  # noqa: E402
    LLMS, LLM_SHORT, TOP_K, build_feature_to_group, load_concepts, load_data,
)

TAU_J = 0.5
KS = (1, 2, 3)


def concept_scores(shap_row, encoded_cols, feature_cols, f2g, n_groups):
    """Summed |attribution| per concept, mapping encoded columns to parent features."""
    tot = np.zeros(n_groups)
    for j, col in enumerate(encoded_cols):
        parent = col if col in f2g else next((f for f in feature_cols if col.startswith(f + "_")), None)
        if parent is None or parent not in f2g:
            continue
        tot[f2g[parent]] += abs(shap_row[j])
    return tot


def topk_features(scores, f2g, k):
    order = np.argsort(scores)[::-1][:k]
    keep = set(order.tolist())
    return {f for f, g in f2g.items() if g in keep}


def main() -> None:
    recs = []
    for ds in get_all_datasets():
        try:
            X, _, fc, ec, meta = load_data(ds)
        except Exception:  # noqa: BLE001
            continue
        parts = {}
        for seed in SEEDS:
            for m in LLMS:
                c = load_concepts(ds, seed, m)
                if not c:
                    continue
                f2g = build_feature_to_group(c, fc)
                if len(f2g) < len(fc) * 0.8:
                    continue
                parts[(seed, m)] = (f2g, len(c))
        for seed in SEEDS:
            np.random.seed(seed)
            Xs = StandardScaler().fit_transform(X)
            cont = meta.get("anomaly_ratio", 0.1)
            if not (0 < cont < 0.5):
                cont = 0.1
            det = IForest(contamination=cont, random_state=seed, n_estimators=100)
            det.fit(Xs)
            top = np.argsort(det.decision_function(Xs))[-TOP_K:]
            try:
                sv = shap.TreeExplainer(det.detector_).shap_values(Xs[top])
            except Exception:  # noqa: BLE001
                continue
            avail = [m for m in LLMS if (seed, m) in parts]
            for ai, gi in enumerate(top):
                sets = {}
                for m in avail:
                    f2g, ng = parts[(seed, m)]
                    sc = concept_scores(sv[ai], ec, fc, f2g, ng)
                    sets[m] = {k: topk_features(sc, f2g, min(k, ng)) for k in KS}
                for a, b in combinations(avail, 2):
                    for k in KS:
                        s1, s2 = sets[a][k], sets[b][k]
                        j = 0.0 if not s1 or not s2 else len(s1 & s2) / len(s1 | s2)
                        recs.append(dict(dataset=ds, seed=seed, anomaly_idx=int(gi), k=k,
                                         a=LLM_SHORT[a], b=LLM_SHORT[b],
                                         jaccard=j, disagree=bool(j < TAU_J)))
    df = pd.DataFrame(recs)
    out = ANALYSIS_DIR / "topk_overlap"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "records.csv", index=False)

    print("TOP-K OVERLAP (dataset-clustered means)\n")
    print(f"{'k':>3}{'disagreement':>16}{'mean Jaccard':>16}{'comparisons':>14}")
    rows = []
    for k in KS:
        d = df[df.k == k]
        dis = d.groupby("dataset")["disagree"].mean().mean()
        jac = d.groupby("dataset")["jaccard"].mean().mean()
        print(f"{k:>3}{dis:>15.1%}{jac:>16.3f}{len(d):>14,}")
        rows.append(dict(k=k, disagreement=dis, mean_jaccard=jac, n=len(d)))
    pd.DataFrame(rows).to_csv(out / "by_k.csv", index=False)

    print("\nMIGRATION PAIRS at k = 1 (dataset-clustered disagreement by backbone pair)\n")
    m = (df[df.k == 1].groupby(["a", "b", "dataset"])["disagree"].mean()
           .groupby(["a", "b"]).mean().sort_values(ascending=False))
    for (a, b), v in m.items():
        print(f"  {a:<14} vs {b:<14} {v:.1%}")
    m.rename("disagreement").reset_index().to_csv(out / "migration_pairs.csv", index=False)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
