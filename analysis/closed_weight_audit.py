#!/usr/bin/env python3
"""Closed-weight supplementary audit using Gemini 2.5 Flash.

The main panel is five open-weight foundation models. This supplementary
audit re-introduces Gemini 2.5 Flash (closed-weight) for a single comparison
to the open-weight panel: does adding a closed-frontier model lower the
disagreement rate, leave it unchanged, or move it in some unexpected
direction?

Uses the archived Gemini partitions in `results/concepts_closed_archived/`
(generated under the same tightened prompt as the main panel) without
running new API calls.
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

OPEN_LLMS = [
    "groq:llama-3.3-70b-versatile",
    "groq:meta-llama/llama-4-scout-17b-16e-instruct",
    "groq:openai/gpt-oss-120b",
    "groq:openai/gpt-oss-20b",
    "groq:qwen/qwen3-32b",
]
CLOSED_LLM = "gemini:gemini-2.5-flash"
CLOSED_ARCHIVE = Path(__file__).resolve().parent.parent / "results" / "concepts_closed_archived"

LLM_SHORT = {
    "groq:llama-3.3-70b-versatile": "Llama 3.3 70B",
    "groq:meta-llama/llama-4-scout-17b-16e-instruct": "Llama 4 Scout",
    "groq:openai/gpt-oss-120b": "GPT-OSS 120B",
    "groq:openai/gpt-oss-20b": "GPT-OSS 20B",
    "groq:qwen/qwen3-32b": "Qwen3 32B",
    CLOSED_LLM: "Gemini 2.5 Flash",
}


def load_partition_open(dataset: str, model: str, seed: int, feature_cols: list[str]) -> np.ndarray | None:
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
    return np.array([f2g.get(f, -1) for f in feature_cols])


def load_partition_closed(dataset: str, seed: int, feature_cols: list[str]) -> np.ndarray | None:
    slug = model_to_slug(CLOSED_LLM)
    path = CLOSED_ARCHIVE / dataset / slug / f"seed_{seed}.json"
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
    return np.array([f2g.get(f, -1) for f in feature_cols])


def main():
    out_dir = Path(ANALYSIS_DIR) / "closed_weight_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = get_all_datasets()
    rows = []

    for ds in datasets:
        meta = load_metadata(ds)
        feature_cols = meta.get("feature_names")
        if not feature_cols:
            continue

        # Pairwise ARI: Gemini vs each open LLM, per seed
        for seed in SEEDS:
            closed = load_partition_closed(ds, seed, feature_cols)
            if closed is None:
                continue
            for open_llm in OPEN_LLMS:
                op = load_partition_open(ds, open_llm, seed, feature_cols)
                if op is None:
                    continue
                ari = adjusted_rand_score(closed, op)
                rows.append({
                    "dataset": ds,
                    "seed": seed,
                    "closed_llm": LLM_SHORT[CLOSED_LLM],
                    "open_llm": LLM_SHORT[open_llm],
                    "ari": ari,
                })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "gemini_vs_open_pairwise.csv", index=False)

    # Per-pair summary
    per_pair = df.groupby("open_llm")["ari"].agg(["mean", "std", "count"]).reset_index()
    per_pair.columns = ["open_llm", "mean_ari_with_gemini", "std_ari", "n_pairs"]
    per_pair.to_csv(out_dir / "gemini_per_open_llm.csv", index=False)

    # Per-dataset summary
    per_ds = df.groupby("dataset")["ari"].agg(["mean", "std", "count"]).reset_index()
    per_ds.columns = ["dataset", "mean_ari_gemini_to_open", "std", "n"]
    per_ds.to_csv(out_dir / "gemini_per_dataset.csv", index=False)

    # Compare: Gemini-to-open mean ARI vs panel-internal ARI (5 LLMs, 10 pairs)
    panel = pd.read_csv(Path(ANALYSIS_DIR) / "cross_llm" / "per_dataset_summary.csv")
    panel_mean_ari = float(panel["mean_ari"].mean())

    gemini_to_open_mean = float(df["ari"].mean())

    # Bootstrap dataset-level CI on Gemini-to-open
    rng = np.random.default_rng(42)
    per_ds_means = df.groupby("dataset")["ari"].mean().to_numpy()
    n = len(per_ds_means)
    boots = rng.choice(per_ds_means, size=(10000, n), replace=True).mean(axis=1)
    g_lo, g_hi = np.percentile(boots, [2.5, 97.5])

    print("=== CLOSED-WEIGHT SUPPLEMENTARY AUDIT ===")
    print(f"Panel-internal mean ARI (5 open-weight LLMs, 10 pairs): {panel_mean_ari:.3f}")
    print(f"Gemini 2.5 Flash vs open-panel mean ARI: {gemini_to_open_mean:.3f}  (95% CI [{g_lo:.3f}, {g_hi:.3f}])")
    print()
    print("Per open LLM:")
    print(per_pair.to_string(index=False))


if __name__ == "__main__":
    main()
