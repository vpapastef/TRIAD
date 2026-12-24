#!/usr/bin/env python3
"""tau_J sensitivity: feature-disagreement rate at thresholds 0.3, 0.4, 0.5, 0.6, 0.7.

The headline 67% rate uses tau_J = 0.5 ("any pair < 0.5") on the per-anomaly
top-concept Jaccards. This script recomputes per-pair Jaccards from the
partition JSONs + records.csv (which stores top-concept names per LLM) and
reports the rate at multiple thresholds.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = _REPO / "results" / "analysis"
CONCEPTS_DIR = _REPO / "results" / "concepts"

LLM_SLUGS = {
    "Llama 3.3":     "groq_llama-3.3-70b-versatile",
    "Llama 4":       "groq_meta-llama_llama-4-scout-17b-16e-instruct",
    "GPT-OSS 120B":  "groq_openai_gpt-oss-120b",
    "GPT-OSS 20B":   "groq_openai_gpt-oss-20b",
    "Qwen":          "groq_qwen_qwen3-32b",
}

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


def load_concept_features(dataset: str, slug: str, seed: int) -> dict[str, set[str]] | None:
    p = CONCEPTS_DIR / dataset / slug / f"seed_{seed}.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    out = {}
    for c in data.get("concepts", []):
        name = c.get("name", "")
        feats = set(c.get("features", []))
        out[name] = feats
    return out


def main():
    records = pd.read_csv(ANALYSIS_DIR / "triage_disagreement" / "records.csv")
    rate_at = {t: [] for t in THRESHOLDS}

    # Include all records (partial-panel rows too), pairing whichever LLMs
    # produced a valid top concept. Aggregation matches per_dataset.csv.
    record_ds = []  # parallel list: which dataset each record belongs to
    for _, row in records.iterrows():
        ds = row["dataset"]
        seed = int(row["seed"])
        top_features = {}
        for short, slug in LLM_SLUGS.items():
            colname = f"top_group_{short}"
            if colname not in row or pd.isna(row[colname]):
                continue
            tg = row[colname]
            partition = load_concept_features(ds, slug, seed)
            if partition is None or tg not in partition:
                continue
            top_features[short] = partition[tg]

        if len(top_features) < 2:
            # Cannot compute any pairwise Jaccard; skip (matches records.csv: a
            # record with <2 valid LLMs has no feature_disagreement defined).
            continue

        pairs = list(combinations(top_features.keys(), 2))
        jaccards = []
        for a, b in pairs:
            s1, s2 = top_features[a], top_features[b]
            if not s1 or not s2:
                jaccards.append(0.0)
            else:
                jaccards.append(len(s1 & s2) / len(s1 | s2))

        for t in THRESHOLDS:
            any_below = any(j < t for j in jaccards)
            rate_at[t].append(any_below)
        record_ds.append(ds)

    print("=== tau_J sensitivity: feature-disagreement rate ===")
    print(f"records used: {len(rate_at[0.5])}")
    print(f"datasets covered: {len(set(record_ds))}")

    # Two parallel rates per threshold:
    #  - record-level mean over all included records (1150 if all 5 LLMs valid throughout)
    #  - dataset-level mean of per-dataset rates (matches bootstrap_cis aggregation)
    df_records = pd.DataFrame({"dataset": record_ds, **{f"t{t}": rate_at[t] for t in THRESHOLDS}})
    rows = []
    for t in THRESHOLDS:
        col = f"t{t}"
        record_mean = float(df_records[col].mean())
        per_ds_mean = float(df_records.groupby("dataset")[col].mean().mean())
        n_records = len(df_records)
        n_datasets = df_records["dataset"].nunique()
        rows.append({
            "tau_J": t,
            "mean_rate": per_ds_mean,           # canonical: dataset-level mean (matches headline)
            "mean_rate_record_level": record_mean,
            "n_records": n_records,
            "n_datasets": n_datasets,
        })
        print(f"  tau_J = {t:.1f}: dataset-mean = {per_ds_mean:.3f}  record-mean = {record_mean:.3f}  "
              f"(n_records={n_records}, n_datasets={n_datasets})")

    out_dir = ANALYSIS_DIR / "tau_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    print(f"\nWrote {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
