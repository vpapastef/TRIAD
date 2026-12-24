#!/usr/bin/env python3
"""
Reliability Metric.

Predicts mean pairwise cross-LLM ARI from dataset characteristics. The goal is
to give practitioners a simple score: "given my dataset, will FM choice matter?"

Dataset features:
  - n_features (d)
  - n_samples
  - anomaly_ratio
  - mean / std feature-name character length
  - feature-name token count mean
  - unique-token vocabulary size
  - token Shannon entropy (how diverse are feature names?)

Target:
  - Mean pairwise ARI per dataset (averaged over seeds and LLM pairs),
    loaded from the cross-LLM agreement analysis output.

Models:
  - Ridge regression
  - RandomForest regressor (captures non-linearities)

Evaluation:
  - Leave-one-dataset-out R^2
  - Feature importance

Threshold for practitioners:
  - Sweep over predicted ARI thresholds, report precision / recall of
    classifying "high-agreement" datasets (those with true ARI >= 0.6).
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import (
    ANALYSIS_DIR,
    get_all_datasets,
    load_metadata,
)


TOKEN_RE = re.compile(r"[^a-zA-Z0-9]+")


def tokenize(name: str) -> list[str]:
    """Split a feature name into lowercase tokens (underscores, spaces, camelCase)."""
    # Insert spaces before camelCase boundaries
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", s)
    tokens = [t.lower() for t in TOKEN_RE.split(s) if t]
    return tokens


def dataset_features(dataset: str) -> dict | None:
    """Extract a fixed feature vector describing a dataset."""
    try:
        meta = load_metadata(dataset)
    except Exception:
        return None

    feature_names = meta.get("feature_names", [])
    if not feature_names:
        return None

    n_features = len(feature_names)
    n_samples = int(meta.get("n_samples", 0))
    anomaly_ratio = float(meta.get("anomaly_ratio", 0.0))

    # Feature-name statistics
    char_lens = [len(f) for f in feature_names]
    token_lists = [tokenize(f) for f in feature_names]
    token_counts = [len(t) for t in token_lists]
    all_tokens = [t for tl in token_lists for t in tl]
    vocab = set(all_tokens)

    if all_tokens:
        counts = Counter(all_tokens)
        total = sum(counts.values())
        probs = [c / total for c in counts.values()]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
    else:
        entropy = 0.0

    return {
        "dataset": dataset,
        "n_features": n_features,
        "n_samples": n_samples,
        "anomaly_ratio": anomaly_ratio,
        "name_char_mean": float(np.mean(char_lens)) if char_lens else 0.0,
        "name_char_std": float(np.std(char_lens)) if char_lens else 0.0,
        "name_token_count_mean": float(np.mean(token_counts)) if token_counts else 0.0,
        "name_vocab_size": len(vocab),
        "name_token_entropy": float(entropy),
        "log_n_features": math.log1p(n_features),
        "log_n_samples": math.log1p(n_samples),
    }


def load_ari_targets() -> dict[str, float]:
    """Load mean pairwise ARI per dataset from cross_llm_agreement output."""
    ari_csv = ANALYSIS_DIR / "cross_llm" / "per_dataset_summary.csv"
    if not ari_csv.exists():
        raise FileNotFoundError(
            f"{ari_csv} missing. Run analysis/cross_llm_agreement.py first."
        )
    df = pd.read_csv(ari_csv)
    return dict(zip(df["dataset"], df["mean_ari"]))


def run():
    targets = load_ari_targets()
    datasets = get_all_datasets()

    rows = []
    for ds in datasets:
        if ds not in targets:
            continue
        feats = dataset_features(ds)
        if feats is None:
            continue
        feats["mean_ari"] = float(targets[ds])
        rows.append(feats)

    if not rows:
        print("No data.")
        return

    df = pd.DataFrame(rows)
    feature_cols = [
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

    X = df[feature_cols].values
    y = df["mean_ari"].values
    n = len(df)
    print(f"Fitting reliability models on {n} datasets\n")

    # LOO cross-validation for honest R^2
    loo = LeaveOneOut()
    preds_ridge = np.zeros(n)
    preds_rf = np.zeros(n)

    for train_idx, test_idx in loo.split(X):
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

    def r2(y_true, y_pred):
        ss_res = float(((y_true - y_pred) ** 2).sum())
        ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
        if ss_tot == 0:
            return 0.0
        return 1.0 - ss_res / ss_tot

    print(f"  Ridge   LOO R^2 = {r2(y, preds_ridge):.3f}")
    print(f"  RF      LOO R^2 = {r2(y, preds_rf):.3f}")

    # Fit on full data for feature importance
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    ridge_full = Ridge(alpha=1.0).fit(X_s, y)
    rf_full = RandomForestRegressor(n_estimators=200, random_state=42).fit(X, y)

    print("\nRidge coefficients (standardised features):")
    for name, c in zip(feature_cols, ridge_full.coef_):
        print(f"  {name:28s}  {c:+.4f}")

    print("\nRF feature importance:")
    importances = sorted(zip(feature_cols, rf_full.feature_importances_), key=lambda x: -x[1])
    for name, imp in importances:
        print(f"  {name:28s}  {imp:.4f}")

    # Classification: high-agreement dataset (ARI >= 0.6) vs not
    high_mask = y >= 0.6
    print(f"\n{high_mask.sum()}/{n} datasets have ARI >= 0.6 (high agreement)")
    if high_mask.sum() > 0 and high_mask.sum() < n:
        # Use RF LOO predictions to classify (RF is the better predictor by R^2)
        # Sweep thresholds
        best_thr = 0.5
        best_f1 = 0.0
        for thr in np.arange(0.3, 0.8, 0.02):
            pred_high = preds_rf >= thr
            tp = int((pred_high & high_mask).sum())
            fp = int((pred_high & ~high_mask).sum())
            fn = int((~pred_high & high_mask).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        pred_high = preds_rf >= best_thr
        tp = int((pred_high & high_mask).sum())
        fp = int((pred_high & ~high_mask).sum())
        fn = int((~pred_high & high_mask).sum())
        tn = int((~pred_high & ~high_mask).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        print(f"\nBest RF threshold = {best_thr:.2f}: precision={prec:.2f} recall={rec:.2f} F1={best_f1:.2f}")
        print(f"  TP={tp} FP={fp} FN={fn} TN={tn}")

    # Save
    out_dir = ANALYSIS_DIR / "reliability"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_out = df.copy()
    df_out["pred_ridge"] = preds_ridge
    df_out["pred_rf"] = preds_rf
    df_out.to_csv(out_dir / "predictions.csv", index=False)

    coef_df = pd.DataFrame({"feature": feature_cols, "ridge_coef": ridge_full.coef_, "rf_importance": rf_full.feature_importances_})
    coef_df.to_csv(out_dir / "feature_importance.csv", index=False)

    print(f"\nSaved predictions -> {out_dir/'predictions.csv'}")
    print(f"Saved importances -> {out_dir/'feature_importance.csv'}")


if __name__ == "__main__":
    run()
