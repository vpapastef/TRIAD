"""Concept-coherence helpers shared by consensus coherence scripts.

Two functions:
    compute_correlation_matrix(dataset)  -> (corr, feature_cols) | None
    compute_coherence_ratio(corr, labels, feature_cols) -> dict
"""

import numpy as np
import pandas as pd

from utils import DATASETS_DIR, load_metadata


def compute_correlation_matrix(dataset: str) -> tuple[np.ndarray, list[str]] | None:
    """Load dataset CSV, one-hot encode categoricals, compute absolute-correlation matrix."""
    data_path = DATASETS_DIR / dataset / "data.csv"
    metadata = load_metadata(dataset)
    feature_names = metadata["feature_names"]

    df = pd.read_csv(data_path)
    df_features = df[feature_names].copy()

    categorical_cols = [
        col for col in feature_names
        if df_features[col].dtype == object or df_features[col].dtype.name == "str"
    ]
    if categorical_cols:
        df_features = pd.get_dummies(df_features, columns=categorical_cols, prefix_sep="_")

    feature_cols = list(df_features.columns)
    X = df_features.values.astype(float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    var = X.var(axis=0)
    mask = var > 1e-10
    X = X[:, mask]
    feature_cols = [feature_cols[i] for i in range(len(feature_cols)) if mask[i]]

    if X.shape[1] < 2:
        return None

    corr = np.abs(np.corrcoef(X.T))
    np.fill_diagonal(corr, 0)
    return corr, feature_cols


def compute_coherence_ratio(
    corr: np.ndarray,
    labels: np.ndarray,
    feature_cols: list[str],
) -> dict:
    """Compute within-concept vs cross-concept mean absolute correlation, and their ratio."""
    n = len(labels)
    within_corrs: list[float] = []
    cross_corrs: list[float] = []

    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] < 0 or labels[j] < 0:
                continue
            val = corr[i, j]
            if np.isnan(val):
                continue
            if labels[i] == labels[j]:
                within_corrs.append(val)
            else:
                cross_corrs.append(val)

    mean_within = float(np.mean(within_corrs)) if within_corrs else 0.0
    mean_cross = float(np.mean(cross_corrs)) if cross_corrs else 1e-10
    ratio = mean_within / max(mean_cross, 1e-10)

    return {
        "mean_within": mean_within,
        "mean_cross": mean_cross,
        "ratio": ratio,
        "n_within_pairs": len(within_corrs),
        "n_cross_pairs": len(cross_corrs),
    }
