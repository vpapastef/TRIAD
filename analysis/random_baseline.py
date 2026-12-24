#!/usr/bin/env python3
"""Random-partition null baseline for the 67% feature-disagreement headline.

For each (dataset, seed, anomaly) record, look up the actual top-concept feature
set sizes per LLM. Then simulate B random "top concepts" of matching sizes drawn
uniformly from the dataset's feature pool. Compute the same "any pair Jaccard
< 0.5" indicator and average over Monte Carlo iterations.

Result: an upper bound on what the disagreement rate would be if the LLMs were
producing random partitions of matching shape. Any observed rate below this
ceiling is evidence of semantic agreement above chance.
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
DATASETS_DIR = _REPO / "datasets"

LLM_SLUGS = {
    "Llama 3.3":     "groq_llama-3.3-70b-versatile",
    "Llama 4":       "groq_meta-llama_llama-4-scout-17b-16e-instruct",
    "GPT-OSS 120B":  "groq_openai_gpt-oss-120b",
    "GPT-OSS 20B":   "groq_openai_gpt-oss-20b",
    "Qwen":          "groq_qwen_qwen3-32b",
}
TAU_J = 0.5
N_MC = 200  # MC iterations per record
SEED = 42


def load_partition(dataset: str, slug: str, seed: int) -> dict[str, set[str]] | None:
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


def load_features(dataset: str) -> list[str] | None:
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

        # Include partial-panel records too. Collect sizes for whichever LLMs
        # are valid; MC draws size-matched random subsets for those only, so
        # the per-record null matches the same pair set used by the observed
        # "any pair < tau_J" indicator in records.csv.
        sizes = []
        for short, slug in LLM_SLUGS.items():
            colname = f"top_group_{short}"
            if pd.isna(row.get(colname)):
                continue
            partition = load_partition(ds, slug, seed)
            if partition is None or row[colname] not in partition:
                continue
            sz = len(partition[row[colname]])
            if sz < 2:
                continue
            sizes.append(sz)
        if len(sizes) < 2:
            continue

        observed_rate.append(bool(row["feature_disagreement"]))
        record_ds.append(ds)

        n_llms_here = len(sizes)
        rate_for_record = 0.0
        for _ in range(N_MC):
            random_sets = []
            for sz in sizes:
                pick = rng.choice(d_total, size=min(sz, d_total), replace=False)
                random_sets.append(set(pick.tolist()))
            any_below = False
            for a, b in combinations(range(n_llms_here), 2):
                s1, s2 = random_sets[a], random_sets[b]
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

    observed_rate = np.array(observed_rate)
    random_rate = np.array(random_rate)
    record_ds = np.array(record_ds)

    # Dataset-level aggregation (canonical) plus record-level for transparency.
    df = pd.DataFrame({"dataset": record_ds, "observed": observed_rate, "random": random_rate})
    per_ds = df.groupby("dataset").agg(observed=("observed", "mean"), random=("random", "mean")).reset_index()
    obs_ds_mean = float(per_ds["observed"].mean())
    rand_ds_mean = float(per_ds["random"].mean())
    obs_rec_mean = float(observed_rate.mean())
    rand_rec_mean = float(random_rate.mean())

    print(f"records used: {len(observed_rate)}  (datasets: {df['dataset'].nunique()})")
    print(f"observed (dataset-mean):       {obs_ds_mean:.4f}")
    print(f"observed (record-mean):        {obs_rec_mean:.4f}")
    print(f"random size-matched (ds-mean): {rand_ds_mean:.4f}")
    print(f"random size-matched (rec-mean):{rand_rec_mean:.4f}")
    print(f"gap (random - observed) ds:    {rand_ds_mean - obs_ds_mean:.4f}")

    out = ANALYSIS_DIR / "random_baseline" / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"metric": "observed",            "rate": obs_ds_mean,  "rate_record_level": obs_rec_mean,  "n_records": len(observed_rate), "n_datasets": df["dataset"].nunique()},
        {"metric": "random_size_matched", "rate": rand_ds_mean, "rate_record_level": rand_rec_mean, "n_records": len(random_rate),   "n_datasets": df["dataset"].nunique()},
    ]).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
