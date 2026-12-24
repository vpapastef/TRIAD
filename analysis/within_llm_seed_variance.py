#!/usr/bin/env python3
"""Within-LLM seed-variance baseline.

For each LLM, computes pairwise ARI across the 5 seeds of the same model on
the same dataset. This baselines the cross-LLM ARI of 0.55 reported in the
analysis answers:

    Is choice variance (cross-LLM) substantively bigger than seed variance
    (within-LLM)?

If within-LLM seed-ARI averages ~0.85 across all five LLMs, the cross-LLM 0.55
finding is strong (LLM choice >> seed noise). If the within-LLM is also
~0.55, the framing softens.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def model_to_slug(model: str) -> str:
    if ":" not in model:
        model = f"gemini:{model}"
    return model.replace(":", "_").replace("/", "_")


from utils import (  # noqa: E402
    ANALYSIS_DIR,
    CONCEPTS_DIR,
    SEEDS,
    get_all_datasets,
    load_metadata,
)

LLMS = [
    "groq:llama-3.3-70b-versatile",
    "groq:meta-llama/llama-4-scout-17b-16e-instruct",
    "groq:openai/gpt-oss-120b",
    "groq:openai/gpt-oss-20b",
    "groq:qwen/qwen3-32b",
]

LLM_SHORT = {
    "groq:llama-3.3-70b-versatile": "Llama 3.3 70B",
    "groq:meta-llama/llama-4-scout-17b-16e-instruct": "Llama 4 Scout",
    "groq:openai/gpt-oss-120b": "GPT-OSS 120B",
    "groq:openai/gpt-oss-20b": "GPT-OSS 20B",
    "groq:qwen/qwen3-32b": "Qwen3 32B",
}


def load_partition_labels(dataset: str, model: str, seed: int, feature_cols: list[str]) -> np.ndarray | None:
    slug = model_to_slug(model)
    path = CONCEPTS_DIR / dataset / slug / f"seed_{seed}.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    concepts = data.get("concepts", [])
    f2g = {}
    for i, c in enumerate(concepts):
        for fname in c.get("features", []):
            if fname in feature_cols:
                f2g[fname] = i
    if len(f2g) < 0.8 * len(feature_cols):
        return None
    labels = np.array([f2g.get(f, -1) for f in feature_cols])
    return labels


def main() -> None:
    out_dir = Path(ANALYSIS_DIR) / "within_llm_seed_variance"
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = get_all_datasets()
    rows = []

    for ds in datasets:
        meta = load_metadata(ds)
        feature_cols = meta.get("features") or meta.get("feature_names")
        if feature_cols is None:
            continue

        for model in LLMS:
            seed_labels = {}
            for seed in SEEDS:
                lab = load_partition_labels(ds, model, seed, feature_cols)
                if lab is not None:
                    seed_labels[seed] = lab
            if len(seed_labels) < 2:
                continue
            for s1, s2 in combinations(seed_labels.keys(), 2):
                ari = adjusted_rand_score(seed_labels[s1], seed_labels[s2])
                rows.append({
                    "dataset": ds,
                    "model": LLM_SHORT[model],
                    "seed1": s1,
                    "seed2": s2,
                    "ari": ari,
                })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "pairwise.csv", index=False)

    # Per-LLM summary across all (dataset, seed-pair) combinations
    per_llm = (
        df.groupby("model")
        .agg(
            mean_within_seed_ari=("ari", "mean"),
            std_within_seed_ari=("ari", "std"),
            n_pairs=("ari", "count"),
        )
        .reset_index()
        .sort_values("mean_within_seed_ari", ascending=False)
    )
    per_llm.to_csv(out_dir / "per_llm_summary.csv", index=False)

    # Per-(dataset, LLM) summary
    per_ds_llm = (
        df.groupby(["dataset", "model"])
        .agg(mean_ari=("ari", "mean"), n_pairs=("ari", "count"))
        .reset_index()
    )
    per_ds_llm.to_csv(out_dir / "per_dataset_llm.csv", index=False)

    overall = df["ari"].mean()
    print("=== WITHIN-LLM seed-variance ARI ===")
    print(f"Overall mean (across LLMs, datasets, seed pairs): {overall:.3f}")
    print()
    print(per_llm.to_string(index=False))
    print()
    print("Compare to cross-LLM mean ARI of 0.55.")
    print(f"Within-LLM is {'higher' if overall > 0.55 else 'lower'} than cross-LLM.")


if __name__ == "__main__":
    main()
