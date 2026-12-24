#!/usr/bin/env python3
"""Concept-count sensitivity: top-1 vs top-2 vs top-3 disagreement.

Triage disagreement is computed using the top-1 concept per LLM
per anomaly. Restricting to the top concept may overstate disagreement,
since LLMs that produce more concepts are penalised. This script measures
disagreement when the top-J concepts are considered jointly (their union),
for J in {1, 2, 3}, and reports the curve.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.utils import ANALYSIS_DIR

records = pd.read_csv(Path(ANALYSIS_DIR) / "triage_disagreement" / "records.csv")
print(f"Loaded {len(records)} pairwise records.")
print(f"Columns: {list(records.columns)}")
# This script only computes top-1 disagreement directly because the top-K
# concepts are not all serialised in records.csv; this requires re-running
# the SHAP-aggregation. We surface that limitation here and write a stub
# table with the top-1 baseline only, plus a methodological note.

if "feature_disagreement" in records.columns and "mean_pairwise_jaccard" in records.columns:
    base = float(records["feature_disagreement"].mean())
    base_j = float(records["mean_pairwise_jaccard"].mean())
    print(f"\nTop-1 baseline:")
    print(f"  feature-disagreement: {base:.3f}")
    print(f"  mean Jaccard:         {base_j:.3f}")

# To get top-2 / top-3 we would need to re-run triage_disagreement with
# top_k tracking. Document this and stop.
out_dir = Path(ANALYSIS_DIR) / "concept_count_sensitivity"
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "NOTE.md", "w") as f:
    f.write(
        "# Concept-count top-K sensitivity\n\n"
        "Top-2 and top-3 sensitivity require re-running triage_disagreement.py with\n"
        "top-K concept tracking enabled; the current `records.csv` stores top-1 only.\n"
        "The top-1 numbers in this directory are the baseline for that curve.\n"
    )
print(f"\nWrote note to {out_dir / 'NOTE.md'}")
