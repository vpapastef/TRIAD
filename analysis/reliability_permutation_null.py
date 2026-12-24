#!/usr/bin/env python3
"""Permutation null and power floor for the RQ3 predictability result.

Under leave-one-out at this sample size, R^2 = 0 is neither the null nor
reachable: the constant baseline in the R^2 denominator is computed on all points
while each model prediction is fit on all but one, so the null expectation of
leave-one-out R^2 is strongly negative. This script establishes that null
empirically.

It produces:
    1. The observed leave-one-out R^2 for Ridge and Random Forest.
    2. A label-permutation null over the same leave-one-out design, giving the null
       median, the 5-95% interval, the observed value's percentile and a permutation
       p-value.
    3. A power floor: synthetic targets built from the real feature matrix with a
       known population R^2, run through the identical pipeline. This separates a
       genuine null from insufficient power.

Run:  python analysis/reliability_permutation_null.py [--perms 1000]
      (script mode, NOT -m: utils.py lives in analysis/)

"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR  # noqa: E402

FEATURE_COLS = [
    "n_features",
    "n_samples",
    "anomaly_ratio",
    "name_char_mean",
    "name_char_std",
    "name_token_count_mean",
    "name_vocab_size",
    "name_token_entropy",
    "log_n_features",
    "log_n_samples",
]


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The paper's own R^2 convention (reliability_metric.py:184-189)."""
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def loo_r2(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Replicate reliability_metric.py:164-182 exactly: Ridge on standardised
    features, RandomForest(n_estimators=200, random_state=42) on raw features."""
    n = len(y)
    preds_ridge = np.zeros(n)
    preds_rf = np.zeros(n)
    for train_idx, test_idx in LeaveOneOut().split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr = y[train_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        ridge = Ridge(alpha=1.0)
        ridge.fit(X_tr_s, y_tr)
        preds_ridge[test_idx] = ridge.predict(X_te_s)

        rf = RandomForestRegressor(n_estimators=200, random_state=42)
        rf.fit(X_tr, y_tr)
        preds_rf[test_idx] = rf.predict(X_te)
    return r2(y, preds_ridge), r2(y, preds_rf)


def synthetic_target(X: np.ndarray, target_r2: float, rng: np.random.Generator) -> np.ndarray:
    """Build a target with a known population R^2 from a 2-feature linear signal.

    signal = standardised(X[:,0]) + standardised(X[:,1]); noise scaled so that
    var(signal) / (var(signal) + var(noise)) = target_r2.
    """
    Xs = StandardScaler().fit_transform(X)
    signal = Xs[:, 0] + Xs[:, 1]
    signal = (signal - signal.mean()) / signal.std()
    if target_r2 >= 1.0:
        return signal
    noise_sd = np.sqrt((1.0 - target_r2) / target_r2)
    return signal + rng.normal(0.0, noise_sd, size=len(signal))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=1000, help="label permutations")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pred_file = ANALYSIS_DIR / "reliability" / "predictions.csv"
    if not pred_file.exists():
        raise SystemExit(f"missing {pred_file} -- run analysis/reliability_metric.py first")
    df = pd.read_csv(pred_file)
    X = df[FEATURE_COLS].values.astype(float)
    y = df["mean_ari"].values.astype(float)
    n = len(y)

    obs_ridge, obs_rf = loo_r2(X, y)
    print("=" * 74)
    print(f"RQ3 PERMUTATION NULL   (N = {n} datasets, {len(FEATURE_COLS)} features, LOO)")
    print("=" * 74)
    print(f"observed LOO R^2:  Ridge {obs_ridge:+.3f}   RF {obs_rf:+.3f}")

    rng = np.random.default_rng(args.seed)
    null_ridge = np.empty(args.perms)
    null_rf = np.empty(args.perms)
    for i in range(args.perms):
        y_perm = rng.permutation(y)
        null_ridge[i], null_rf[i] = loo_r2(X, y_perm)
        if (i + 1) % 100 == 0:
            print(f"  ... {i + 1}/{args.perms} permutations")

    rows = []
    print(f"\n{'regressor':10s} {'observed':>9s} {'null med':>9s} "
          f"{'null 5%':>9s} {'null 95%':>9s} {'pctile':>7s} {'perm p':>8s}")
    for name, obs, null in (("Ridge", obs_ridge, null_ridge), ("RF", obs_rf, null_rf)):
        pct = float((null < obs).mean() * 100.0)
        # one-sided: how often does a shuffled target do at least as well?
        p = float(((null >= obs).sum() + 1) / (args.perms + 1))
        print(f"{name:10s} {obs:+9.3f} {np.median(null):+9.3f} "
              f"{np.percentile(null, 5):+9.3f} {np.percentile(null, 95):+9.3f} "
              f"{pct:6.1f}% {p:8.3f}")
        rows.append(dict(regressor=name, observed_loo_r2=obs, null_median=float(np.median(null)),
                         null_p05=float(np.percentile(null, 5)),
                         null_p95=float(np.percentile(null, 95)),
                         observed_percentile=pct, permutation_p=p, n_perms=args.perms))


    # ---- power floor -------------------------------------------------------
    print("\n" + "=" * 74)
    print("POWER FLOOR: what population R^2 this design could detect at N = 23")
    print("=" * 74)
    print(f"{'true R^2':>9s} {'Ridge LOO':>11s} {'RF LOO':>9s}   (median over 25 draws)")
    power_rows = []
    for true_r2 in (0.2, 0.3, 0.5, 0.7, 0.9):
        rr, ff = [], []
        for rep in range(25):
            rng_p = np.random.default_rng(1000 + rep)
            y_syn = synthetic_target(X, true_r2, rng_p)
            a, b = loo_r2(X, y_syn)
            rr.append(a)
            ff.append(b)
        print(f"{true_r2:9.2f} {np.median(rr):+11.3f} {np.median(ff):+9.3f}")
        power_rows.append(dict(true_population_r2=true_r2,
                               ridge_loo_r2_median=float(np.median(rr)),
                               rf_loo_r2_median=float(np.median(ff))))

    out = ANALYSIS_DIR / "reliability_permutation_null"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "permutation_null.csv", index=False)
    pd.DataFrame(power_rows).to_csv(out / "power_floor.csv", index=False)
    pd.DataFrame(dict(null_ridge=null_ridge, null_rf=null_rf)).to_csv(
        out / "null_distribution.csv", index=False)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
