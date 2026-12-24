#!/usr/bin/env python3
"""Failure-mode counts table.

For each (LLM, dataset) cell, count valid partitions (out of 5 seeds).
Output a (5 LLM x 23 dataset) table of success rates plus a small summary
table per LLM of total successes and the dominant failure pattern (read
from the regen log files when present).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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

LOG_DIR = Path("/tmp")
LOG_PATTERNS = {
    "singleton-collapse": re.compile(r"only 1 feature\(s\)", re.IGNORECASE),
    "incomplete-coverage": re.compile(r"not all features assigned|uncovered features", re.IGNORECASE),
    "hallucinated-feature": re.compile(r"references unknown feature|references? unknown", re.IGNORECASE),
    "rate-limit": re.compile(r"rate limited \(429\)", re.IGNORECASE),
    "api-413": re.compile(r"413 ", re.IGNORECASE),
}


def parse_log_failure_modes() -> dict[str, dict[str, int]]:
    """Per-LLM dominant failure mode counts read from regen logs."""
    counts = {LLM_SHORT[m]: {k: 0 for k in LOG_PATTERNS} for m in LLMS}
    for log_file in LOG_DIR.glob("regen_*.log"):
        for slug, short in [(model_to_slug(m), LLM_SHORT[m]) for m in LLMS]:
            if slug in log_file.name:
                try:
                    text = log_file.read_text(errors="ignore")
                except Exception:
                    continue
                for fail_name, pat in LOG_PATTERNS.items():
                    counts[short][fail_name] += len(pat.findall(text))
                break
    return counts


def main():
    out_dir = Path(ANALYSIS_DIR) / "failure_mode_counts"
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = get_all_datasets()

    rows = []
    for ds in datasets:
        for model in LLMS:
            slug = model_to_slug(model)
            ds_dir = CONCEPTS_DIR / ds / slug
            n_valid = 0
            for seed in SEEDS:
                if (ds_dir / f"seed_{seed}.json").exists():
                    n_valid += 1
            rows.append({
                "dataset": ds,
                "model": LLM_SHORT[model],
                "n_valid_seeds": n_valid,
                "n_target_seeds": len(SEEDS),
                "success_rate": n_valid / len(SEEDS),
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_dataset_per_model.csv", index=False)

    per_llm = (
        df.groupby("model")
        .agg(
            n_valid=("n_valid_seeds", "sum"),
            n_target=("n_target_seeds", "sum"),
            success_rate=("success_rate", "mean"),
            n_datasets_zero_seeds=("n_valid_seeds", lambda s: int((s == 0).sum())),
        )
        .reset_index()
        .sort_values("success_rate", ascending=False)
    )
    per_llm["pct_complete"] = per_llm["n_valid"] / per_llm["n_target"]

    failure_mode_counts = parse_log_failure_modes()
    per_llm["dominant_failure_mode"] = per_llm["model"].apply(
        lambda m: max(failure_mode_counts.get(m, {}).items(), key=lambda x: x[1])[0]
        if any(failure_mode_counts.get(m, {}).values()) else "n/a"
    )

    per_llm.to_csv(out_dir / "per_llm_summary.csv", index=False)

    # Datasets where any LLM failed all seeds
    completely_failed = df[df["n_valid_seeds"] == 0]
    completely_failed.to_csv(out_dir / "complete_failures.csv", index=False)

    print("=== FAILURE-MODE COUNTS ===")
    print()
    print("Per-LLM summary (success rate over 23 datasets x 5 seeds = 115 cells):")
    print(per_llm[["model", "n_valid", "n_target", "pct_complete", "n_datasets_zero_seeds", "dominant_failure_mode"]].to_string(index=False))
    print()
    print("Cells with zero valid seeds:")
    print(completely_failed[["model", "dataset"]].to_string(index=False))


if __name__ == "__main__":
    main()
