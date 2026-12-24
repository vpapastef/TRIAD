#!/usr/bin/env python3
"""Per-pair random null baselines.

A null computed with an "any pair below tau_J" rollup calibrates a rollup headline
and nothing else. Where the per-pair rate is the primary measure it needs a per-pair
null, otherwise the rate is quoted against a ceiling built from a different
estimator.

This script recomputes both nulls under both estimators, so the per-pair rate has a
matched ceiling and the any-pair columns serve as a reproduction control.

Monte-Carlo draws, tau_J and the record set are unchanged from
analysis/random_baseline.py and analysis/random_partition_baseline.py; the only
change is that the per-record indicator is also aggregated as a mean over pairs,
not only as a max.

Output: results/analysis/random_baseline/summary_perpair.csv
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import random_baseline as rb                    # noqa: E402
import random_partition_baseline as rpb         # noqa: E402

TAU_J = 0.5
N_MC = 200
SEED = 42


def jac(s1: set, s2: set) -> float:
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def both_estimators(sets: list[set]) -> tuple[float, float]:
    """Return (any_pair_indicator, per_pair_rate) for one MC draw."""
    flags = [jac(sets[a], sets[b]) < TAU_J for a, b in combinations(range(len(sets)), 2)]
    return float(any(flags)), float(np.mean(flags))


def run() -> pd.DataFrame:
    records = pd.read_csv(rb.ANALYSIS_DIR / "triage_disagreement" / "records.csv")
    rng_sub = np.random.default_rng(SEED)
    rng_par = np.random.default_rng(SEED)
    rows = []

    for _, row in records.iterrows():
        ds, seed = row["dataset"], int(row["seed"])

        # ---- random SUBSET null (matches random_baseline.py) ----
        feats = rb.load_features(ds)
        sizes = []
        if feats is not None:
            for short, slug in rb.LLM_SLUGS.items():
                col = f"top_group_{short}"
                if pd.isna(row.get(col)):
                    continue
                part = rb.load_partition(ds, slug, seed)
                if part is None or row[col] not in part:
                    continue
                sz = len(part[row[col]])
                if sz < 2:
                    continue
                sizes.append(sz)

        # ---- random PARTITION null (matches random_partition_baseline.py) ----
        feats_p = rpb.load_features(ds)
        ks = []
        if feats_p is not None and len(feats_p) >= 4:
            d_total_p = len(feats_p)
            for short, slug in rpb.LLM_SLUGS.items():
                col = f"top_group_{short}"
                if pd.isna(row.get(col)):
                    continue
                part = rpb.load_partition(ds, slug, seed)
                if part is None:
                    continue
                k_m = len(part)
                if k_m < 2 or d_total_p // k_m < 2:
                    k_m = max(2, d_total_p // 2)
                ks.append(k_m)

        rec = {"dataset": ds, "observed_any": bool(row["feature_disagreement"])}

        if feats is not None and len(sizes) >= 2:
            d_total = len(feats)
            a_acc = p_acc = 0.0
            for _ in range(N_MC):
                draws = [set(rng_sub.choice(d_total, size=min(sz, d_total),
                                            replace=False).tolist()) for sz in sizes]
                a, p = both_estimators(draws)
                a_acc += a; p_acc += p
            rec["subset_any"] = a_acc / N_MC
            rec["subset_perpair"] = p_acc / N_MC

        if ks and len(ks) >= 2:
            a_acc = p_acc = 0.0
            for _ in range(N_MC):
                draws = [rpb.random_partition_top(rng_par, d_total_p, k) for k in ks]
                a, p = both_estimators(draws)
                a_acc += a; p_acc += p
            rec["partition_any"] = a_acc / N_MC
            rec["partition_perpair"] = p_acc / N_MC

        rows.append(rec)

    return pd.DataFrame(rows)


def main() -> None:
    df = run()
    out_rows = []
    print(f"records: {len(df)}   datasets: {df.dataset.nunique()}\n")
    print(f"{'null':<28}{'any-pair':>12}{'per-pair':>12}   (dataset-clustered means)")
    print("-" * 66)
    for name, a_col, p_col, published in [
        ("random subset",    "subset_any",    "subset_perpair",    0.975),
        ("random partition", "partition_any", "partition_perpair", 0.996),
    ]:
        sub = df.dropna(subset=[a_col, p_col])
        a = sub.groupby("dataset")[a_col].mean().mean()
        p = sub.groupby("dataset")[p_col].mean().mean()
        flag = "OK" if abs(a - published) < 0.02 else f"DRIFT vs published {published:.3f}"
        print(f"{name:<28}{a:>11.1%}{p:>12.1%}   [{flag}]")
        out_rows.append(dict(null=name, any_pair=a, per_pair=p,
                             published_any_pair=published,
                             n_records=len(sub), n_datasets=sub.dataset.nunique()))

    out = rb.ANALYSIS_DIR / "random_baseline" / "summary_perpair.csv"
    pd.DataFrame(out_rows).to_csv(out, index=False)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
