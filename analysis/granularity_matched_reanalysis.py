#!/usr/bin/env python3
"""Per-pair and concept-count-matched reanalysis of the top-concept churn effect.

TWO ESTIMATOR QUESTIONS THIS SCRIPT ANSWERS:

 (a) ESTIMATOR CHOICE. An "any pair among up to five partitions breaches tau_J"
     rollup (see within_llm_top_concept.py) is a maximum over pairs: it grows with
     the number of pairs compared, so it is a screening statistic rather than an
     effect size. This script also reports the PER-PAIR rate, which is the quantity
     a practitioner swapping one backbone actually faces.

 (b) CONCEPT-COUNT CONFOUND. Jaccard is size-bounded (J <= min/max), and the top
     concept is the argmax of a sum over the group, so it is size-biased. Mean
     concept count differs across backbones. If cross-model pairs disagree on k more
     often than within-model seed pairs do, part of the measured excess would be a
     granularity artefact rather than a semantic one. Matching on k tests that.

OUTPUTS
    per_pair_records.csv  one row per compared partition pair, both arms, with
                          k, top-concept sizes, Jaccard and the disagree flag
    summary.csv           cross vs within under four estimators, each with a
                          dataset-clustered bootstrap CI on the excess
    delta_k_curve.csv     disagreement rate as a function of |k_a - k_b|

Run:  python analysis/granularity_matched_reanalysis.py

"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from pyod.models.iforest import IForest
from scipy import stats
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR, SEEDS, get_all_datasets  # noqa: E402
from triage_disagreement import (  # noqa: E402
    LLMS,
    LLM_SHORT,
    TOP_K,
    aggregate_shap_by_group,
    build_feature_to_group,
    load_concepts,
    load_data,
)

TAU_J = 0.5
COVERAGE_GATE = 0.8  # the undisclosed gate used throughout the paper's pipeline
N_BOOT = 10_000
RNG = np.random.default_rng(0)


def top_feature_set(shap_row, encoded_cols, feature_cols, concepts, f2g) -> set[str]:
    top_g, _ = aggregate_shap_by_group(shap_row, encoded_cols, feature_cols, f2g, len(concepts))
    return {f for f, g in f2g.items() if g == top_g}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0  # matches the implementation (triage_disagreement.py:257-258)
    return len(a & b) / len(a | b)


def analyse_dataset(dataset: str) -> list[dict]:
    try:
        X, _, feature_cols, encoded_cols, meta = load_data(dataset)
    except Exception as exc:  # noqa: BLE001
        print(f"  skip {dataset}: {exc}")
        return []

    parts: dict[tuple[int, str], tuple] = {}
    for seed in SEEDS:
        for model in LLMS:
            concepts = load_concepts(dataset, seed, model)
            if concepts is None:
                continue
            f2g = build_feature_to_group(concepts, feature_cols)
            if len(f2g) < len(feature_cols) * COVERAGE_GATE:
                continue
            parts[(seed, model)] = (concepts, f2g, len(concepts))

    records: list[dict] = []
    for seed in SEEDS:
        np.random.seed(seed)
        X_scaled = StandardScaler().fit_transform(X)
        contamination = meta.get("anomaly_ratio", meta.get("outlier_ratio", 0.1))
        if contamination <= 0 or contamination >= 0.5:
            contamination = 0.1
        det = IForest(contamination=contamination, random_state=seed, n_estimators=100)
        det.fit(X_scaled)
        scores = det.decision_function(X_scaled)
        top_idx = np.argsort(scores)[-TOP_K:]
        try:
            shap_values = shap.TreeExplainer(det.detector_).shap_values(X_scaled[top_idx])
        except Exception:  # noqa: BLE001
            continue

        for ai, gidx in enumerate(top_idx):
            row = shap_values[ai]

            def entry(key):
                concepts, f2g, k = parts[key]
                return top_feature_set(row, encoded_cols, feature_cols, concepts, f2g), k

            # CROSS-model: models at this seed, on this anomaly's fixed attributions
            avail = [m for m in LLMS if (seed, m) in parts]
            for m1, m2 in combinations(avail, 2):
                f1, k1 = entry((seed, m1))
                f2, k2 = entry((seed, m2))
                j = jaccard(f1, f2)
                records.append(dict(
                    dataset=dataset, seed=seed, anomaly_idx=int(gidx), arm="cross_llm",
                    a=LLM_SHORT[m1], b=LLM_SHORT[m2], seed_a=seed, seed_b=seed,
                    k_a=k1, k_b=k2, size_a=len(f1), size_b=len(f2),
                    jaccard=j, disagree=bool(j < TAU_J),
                    n_partitions_in_cell=len(avail)))

            # WITHIN-model: one model's seed-partitions, same fixed attributions
            for m in LLMS:
                seeds_ok = [s for s in SEEDS if (s, m) in parts]
                for s1, s2 in combinations(seeds_ok, 2):
                    f1, k1 = entry((s1, m))
                    f2, k2 = entry((s2, m))
                    j = jaccard(f1, f2)
                    records.append(dict(
                        dataset=dataset, seed=seed, anomaly_idx=int(gidx), arm="within_llm",
                        a=LLM_SHORT[m], b=LLM_SHORT[m], seed_a=s1, seed_b=s2,
                        k_a=k1, k_b=k2, size_a=len(f1), size_b=len(f2),
                        jaccard=j, disagree=bool(j < TAU_J),
                        n_partitions_in_cell=len(seeds_ok)))
    return records


def cluster_boot_diff(df: pd.DataFrame, mask=None) -> tuple[float, float, float, int, int]:
    """Dataset-clustered bootstrap on (cross - within), computed per dataset."""
    d = df if mask is None else df[mask]
    per_ds = d.groupby(["dataset", "arm"])["disagree"].mean().unstack()
    per_ds = per_ds.dropna(subset=["cross_llm", "within_llm"])
    diff = (per_ds["cross_llm"] - per_ds["within_llm"]).values
    if len(diff) < 2:
        return (float("nan"),) * 3 + (0, 0)
    boots = [RNG.choice(diff, size=len(diff), replace=True).mean() for _ in range(N_BOOT)]
    p = float(stats.wilcoxon(per_ds["cross_llm"], per_ds["within_llm"]).pvalue)
    return (float(diff.mean() * 100), float(np.percentile(boots, 2.5) * 100),
            float(np.percentile(boots, 97.5) * 100), p, int((diff > 0).sum()), len(diff))


def report(df: pd.DataFrame, label: str, rows: list[dict]) -> None:
    cross = df[df.arm == "cross_llm"]["disagree"].mean()
    within = df[df.arm == "within_llm"]["disagree"].mean()
    per_ds = df.groupby(["dataset", "arm"])["disagree"].mean().unstack().dropna()
    macro_c, macro_w = per_ds["cross_llm"].mean(), per_ds["within_llm"].mean()
    out = cluster_boot_diff(df)
    mean_pp, lo, hi, p, pos, nds = out
    print(f"\n{label}")
    print(f"  pooled   cross {cross:6.1%}   within {within:6.1%}   excess {(cross-within)*100:5.1f} pp")
    print(f"  macro    cross {macro_c:6.1%}   within {macro_w:6.1%}   excess {mean_pp:5.1f} pp"
          f"   95% CI [{lo:.1f}, {hi:.1f}]  wilcoxon p={p:.2e}  positive on {pos}/{nds} datasets")
    rows.append(dict(estimator=label, pooled_cross=cross, pooled_within=within,
                     pooled_excess_pp=(cross - within) * 100, macro_cross=macro_c,
                     macro_within=macro_w, macro_excess_pp=mean_pp, ci_low_pp=lo,
                     ci_high_pp=hi, wilcoxon_p=p, datasets_positive=pos, n_datasets=nds))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize-only", action="store_true",
                    help="rebuild summary.csv from an existing per_pair_records.csv")
    args = ap.parse_args()

    out = ANALYSIS_DIR / "granularity_matched"
    if args.summarize_only:
        df = pd.read_csv(out / "per_pair_records.csv")
    else:
        all_records: list[dict] = []
        for ds in get_all_datasets():
            print(f"processing {ds} ...")
            all_records.extend(analyse_dataset(ds))
        df = pd.DataFrame(all_records)
        if df.empty:
            raise SystemExit("no records produced")
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "per_pair_records.csv", index=False)

    print("\n" + "=" * 78)
    print("PER-PAIR AND GRANULARITY-MATCHED REANALYSIS")
    print("=" * 78)
    print(f"pairs compared: {len(df):,}  "
          f"(cross {int((df.arm=='cross_llm').sum()):,} / within {int((df.arm=='within_llm').sum()):,})")

    # 1. the paper's own estimator, for continuity: any-pair rollup per anomaly
    # The cross arm is a maximum over every model pair for an anomaly; the within
    # arm is a maximum over one model's seed pairs, so it keeps `a` in the key.
    roll = pd.concat([
        df[df.arm == "cross_llm"]
          .groupby(["dataset", "seed", "anomaly_idx"])["disagree"].max()
          .reset_index().assign(arm="cross_llm"),
        df[df.arm == "within_llm"]
          .groupby(["dataset", "seed", "anomaly_idx", "a"])["disagree"].max()
          .reset_index().assign(arm="within_llm"),
    ], ignore_index=True)
    rows: list[dict] = []
    report(roll, "ANY-PAIR ROLLUP (screening statistic; Table 1 row 1)", rows)

    # 2. per-pair
    report(df, "PER-PAIR (the effect of swapping ONE backbone)", rows)

    # 3. per-pair, concept-count matched
    report(df[df.k_a == df.k_b], "PER-PAIR, CONCEPT-COUNT MATCHED (k_a == k_b)", rows)

    # 4. per-pair, matched and excluding degenerate single-concept partitions
    ok = (df.k_a >= 2) & (df.k_b >= 2)
    report(df[(df.k_a == df.k_b) & ok],
           "PER-PAIR, k-MATCHED, EXCLUDING k=1 PARTITIONS (4 in the pool)", rows)

    print("\n" + "-" * 78)
    print("WHY THE ARMS ARE NOT MATCHED ON THE NUISANCE VARIABLE")
    print("-" * 78)
    for arm in ("cross_llm", "within_llm"):
        a = df[df.arm == arm]
        same_k = (a.k_a == a.k_b).mean()
        ident = (a.jaccard == 1.0).mean()
        print(f"  {arm:11s} shares k on {same_k:5.1%} of pairs; "
              f"top-concept sets identical on {ident:5.1%}")
    print("  -> if these differ a lot, subtracting one rate from the other is not")
    print("     'isolating backbone choice', it is partly measuring granularity.")

    print("\n" + "-" * 78)
    print("HOW MUCH OF THE DISAGREEMENT IS FORCED BY CARDINALITY ALONE")
    print("-" * 78)
    dis = df[df.disagree]
    ratio = np.minimum(dis.size_a, dis.size_b) / np.maximum(dis.size_a, dis.size_b)
    print(f"  of {len(dis):,} disagreeing pairs, {float((ratio < TAU_J).mean()):.1%} have a "
          f"top-concept size ratio < {TAU_J}")
    print(f"  (J < {TAU_J} is then guaranteed regardless of which features overlap)")

    curve = (df.assign(dk=(df.k_a - df.k_b).abs().clip(upper=5))
               .groupby(["arm", "dk"])["disagree"].agg(["mean", "size"]).reset_index())
    print("\ndisagreement rate by |k_a - k_b|:")
    print(curve.round(3).to_string(index=False))

    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    curve.to_csv(out / "delta_k_curve.csv", index=False)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
