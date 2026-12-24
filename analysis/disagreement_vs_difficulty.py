#!/usr/bin/env python3
"""Does triage disagreement correlate with anomaly difficulty or confidence?

Two proxies are tested, because "difficulty" and "confidence" mean different things
for an unsupervised detector:

  1. DETECTOR CONFIDENCE -- the Isolation Forest anomaly score, and the rank of the
     anomaly within the top-K selected per seed. A more extreme score is a more
     confident detection.

  2. ATTRIBUTION MARGIN -- the share of total |attribution| carried by the top
     concept. This is the quantity the triage signal is an argmax over: when one
     concept dominates, the argmax is stable under a change of partition; when the
     attribution is spread evenly, a small change of grouping flips it. This is the
     more direct notion of "difficulty" for the signal this paper measures.

CAVEAT, reported in the output: anomalies are the ten highest-scoring per seed, so
the score range is already truncated to the extreme tail. A weak score correlation
is therefore evidence about that tail, not about the full score distribution.

Output: results/analysis/disagreement_vs_difficulty/
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from pyod.models.iforest import IForest

warnings.filterwarnings("ignore")
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR, SEEDS, get_all_datasets  # noqa: E402
from triage_disagreement import load_data  # noqa: E402


def detector_scores() -> pd.DataFrame:
    rows = []
    for ds in get_all_datasets():
        try:
            X, _, fc, ec, meta = load_data(ds)
        except Exception:  # noqa: BLE001
            continue
        Xs = StandardScaler().fit_transform(X)
        cont = meta.get("anomaly_ratio", 0.1)
        if not (0 < cont < 0.5):
            cont = 0.1
        for seed in SEEDS:
            np.random.seed(seed)
            det = IForest(contamination=cont, random_state=seed, n_estimators=100)
            det.fit(Xs)
            sc = det.decision_function(Xs)
            thr = np.quantile(sc, 1 - cont)
            top = np.argsort(sc)[-10:]
            for idx in top:
                rows.append(dict(dataset=ds, seed=seed, anomaly_idx=int(idx),
                                 score=float(sc[idx]),
                                 score_z=float((sc[idx] - sc.mean()) / (sc.std() + 1e-12)),
                                 margin_over_threshold=float(sc[idx] - thr)))
    return pd.DataFrame(rows)


def main() -> None:
    pp = pd.read_csv(ANALYSIS_DIR / "granularity_matched" / "per_pair_records.csv")
    dis = (pp[pp.arm == "cross_llm"]
           .groupby(["dataset", "seed", "anomaly_idx"])["disagree"].mean()
           .rename("disagree").reset_index())

    rec = pd.read_csv(ANALYSIS_DIR / "triage_disagreement" / "records.csv")
    tf = [c for c in rec.columns if c.startswith("top_frac_")]
    rec["attr_margin"] = rec[tf].mean(axis=1, skipna=True)
    rec = rec[["dataset", "seed", "anomaly_idx", "anomaly_rank", "attr_margin"]]

    sc = detector_scores()
    df = dis.merge(rec, on=["dataset", "seed", "anomaly_idx"], how="inner") \
            .merge(sc,  on=["dataset", "seed", "anomaly_idx"], how="left")

    print(f"anomalies matched: {len(df)}  datasets: {df.dataset.nunique()}\n")
    print("SPEARMAN CORRELATION with per-pair disagreement")
    print(f"{'predictor':<26}{'pooled rho':>12}{'p':>11}{'median within-dataset rho':>28}")
    out = []
    for col, label in [("score_z", "detector score (z)"),
                       ("margin_over_threshold", "margin over threshold"),
                       ("anomaly_rank", "rank within top-10"),
                       ("attr_margin", "top-concept attribution share")]:
        d = df.dropna(subset=[col, "disagree"])
        rho, p = stats.spearmanr(d[col], d["disagree"])
        within = d.groupby("dataset").apply(
            lambda g: stats.spearmanr(g[col], g["disagree"])[0] if g[col].nunique() > 2 else np.nan)
        print(f"  {label:<24}{rho:>12.3f}{p:>11.1e}{np.nanmedian(within):>28.3f}")
        out.append(dict(predictor=label, pooled_rho=rho, pooled_p=p,
                        median_within_dataset_rho=float(np.nanmedian(within)),
                        n=len(d)))

    print("\nCAVEAT: anomalies are the ten highest-scoring per seed, so the score range")
    print("is truncated to the extreme tail; a weak score correlation is evidence about")
    print("that tail only. The attribution-margin predictor is not affected by this.")

    o = ANALYSIS_DIR / "disagreement_vs_difficulty"
    o.mkdir(parents=True, exist_ok=True)
    df.to_csv(o / "per_anomaly.csv", index=False)
    pd.DataFrame(out).to_csv(o / "correlations.csv", index=False)
    print(f"\nsaved -> {o}")


if __name__ == "__main__":
    main()
