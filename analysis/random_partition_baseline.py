#!/usr/bin/env python3
"""Random-PARTITION null baseline (tighter than random-subset).

For each (dataset, seed, anomaly), look up the actual concept count k_m per LLM.
Generate 5 random partitions of the dataset's features into matched k_m groups
each. Pick the largest group as the "top concept" (mimicking the SHAP-aggregation
top-pick in expectation). Compute the same "any pair Jaccard < 0.5" indicator.

Random subsets are not partition-structured and may give a different
(likely higher) null than random partitions matching the LLM output
structure. This baseline matches that structure.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = _REPO / "results" / "analysis"
CONCEPTS_DIR = _REPO / "results" / "concepts"
DATASETS_DIR = _REPO / "datasets"

LLM_SLUGS = {
    "Llama 3.3":     "groq_llama-3.3-70b-versatile",
    "Llama 4":       "groq_meta-llama_llama-4-scout-17b-16e-instruct",
    "GPT-OSS 120B":  "groq_openai_gpt-oss-120b",
    "GPT-OSS 20B":   "groq_openai_gpt-oss-20b",
    "Qwen":          "groq_qwen_qwen3-32b",
}
TAU_J = 0.5
N_MC = 200
SEED = 42


def load_partition(dataset: str, slug: str, seed: int):
    p = CONCEPTS_DIR / dataset / slug / f"seed_{seed}.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    return [(c.get("name", ""), set(c.get("features", []))) for c in data.get("concepts", [])]


def load_features(dataset: str):
    meta = DATASETS_DIR / dataset / "metadata.json"
    if meta.exists():
        d = json.loads(meta.read_text())
        if "feature_names" in d:
            return list(d["feature_names"])
    csv = DATASETS_DIR / dataset / "data.csv"
    if csv.exists():
        cols = list(pd.read_csv(csv, nrows=1).columns)
        cols = [c for c in cols if c.lower() not in {"class", "label", "y"}]
        return cols
    return None


def random_partition_top(rng, d_total: int, k: int) -> set[int]:
    """Generate a random partition with each group >= 2 features (matching the
    tightened LLM prompt's minItems constraint). Constructive algorithm:
    1) randomly permute features
    2) preallocate 2 features to each of k groups
    3) distribute remaining d_total - 2k features uniformly across groups
    4) return the LARGEST group as the top concept (mimicking SHAP-aggregation pick)
    """
    if d_total < 2 * k:
        # cannot satisfy minItems>=2 for k groups; fall back to k = d_total // 2
        k = max(2, d_total // 2)
    perm = rng.permutation(d_total)
    groups = [set(perm[2 * i : 2 * (i + 1)].tolist()) for i in range(k)]
    extras = perm[2 * k :]
    if len(extras) > 0:
        assigns = rng.integers(low=0, high=k, size=len(extras))
        for f, a in zip(extras, assigns):
            groups[int(a)].add(int(f))
    sizes = [len(g) for g in groups]
    top_idx = int(np.argmax(sizes))
    return groups[top_idx]


def main():
    rng = np.random.default_rng(SEED)
    records = pd.read_csv(ANALYSIS_DIR / "triage_disagreement" / "records.csv")

    observed_rate = []
    random_rate = []
    record_ds = []

    for _, row in records.iterrows():
        ds = row["dataset"]
        seed = int(row["seed"])
        feats_all = load_features(ds)
        if feats_all is None:
            continue
        d_total = len(feats_all)
        if d_total < 4:  # need at least 2 groups of 2 features
            continue

        # Include partial-panel records. Collect k for whichever LLMs are
        # valid; MC draws random partitions for those only.
        ks = []
        for short, slug in LLM_SLUGS.items():
            colname = f"top_group_{short}"
            if pd.isna(row.get(colname)):
                continue
            partition = load_partition(ds, slug, seed)
            if partition is None:
                continue
            k_m = len(partition)
            if k_m < 2 or d_total // k_m < 2:
                k_m = max(2, d_total // 2)
            ks.append(k_m)
        if len(ks) < 2:
            continue

        observed_rate.append(bool(row["feature_disagreement"]))
        record_ds.append(ds)

        n_here = len(ks)
        rate_for_record = 0.0
        for _ in range(N_MC):
            random_tops = [random_partition_top(rng, d_total, k) for k in ks]
            any_below = False
            for a, b in combinations(range(n_here), 2):
                s1, s2 = random_tops[a], random_tops[b]
                if not s1 or not s2:
                    j = 0.0
                else:
                    j = len(s1 & s2) / len(s1 | s2)
                if j < TAU_J:
                    any_below = True
                    break
            rate_for_record += float(any_below)
        rate_for_record /= N_MC
        random_rate.append(rate_for_record)

    df = pd.DataFrame({"dataset": record_ds, "observed": observed_rate, "random": random_rate})
    per_ds = df.groupby("dataset").agg(observed=("observed", "mean"), random=("random", "mean")).reset_index()
    obs_ds, rand_ds = float(per_ds["observed"].mean()), float(per_ds["random"].mean())
    obs_rec, rand_rec = float(df["observed"].mean()), float(df["random"].mean())

    print(f"records used: {len(df)}  (datasets: {df['dataset'].nunique()})")
    print(f"observed (dataset-mean):           {obs_ds:.4f}")
    print(f"observed (record-mean):            {obs_rec:.4f}")
    print(f"random partition (dataset-mean):   {rand_ds:.4f}")
    print(f"random partition (record-mean):    {rand_rec:.4f}")
    print(f"gap (random_partition - observed): {rand_ds - obs_ds:.4f}")

    out = ANALYSIS_DIR / "random_baseline" / "summary_partition.csv"
    pd.DataFrame([
        {"metric": "observed",             "rate": obs_ds,  "rate_record_level": obs_rec,  "n_records": len(df), "n_datasets": df["dataset"].nunique()},
        {"metric": "random_partition_top", "rate": rand_ds, "rate_record_level": rand_rec, "n_records": len(df), "n_datasets": df["dataset"].nunique()},
    ]).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
