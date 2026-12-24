#!/usr/bin/env python3
"""Dataset-matched (paired) coherence comparison for RQ4.

The per-condition coherence means are each computed over that condition's own
valid datasets, so n differs between conditions, and a model with total partition
failures has its own worst schemas dropped from its own quality mean (see
consensus_coherence.py). This script compares the conditions on complete cases
only, with dispersion and paired tests.

It produces:
    1. The unpaired per-condition means reproduced, beside complete-case paired means.
    2. Mean per-dataset rank and times-ranked-last per condition.
    3. Friedman across all conditions on complete cases, plus pairwise paired t and
       Wilcoxon against Consensus, Holm-corrected.
    4. Dataset-clustered bootstrap CIs on each condition's mean and on the
       Consensus-minus-best-single-LLM difference.
    5. The same treatment for the alternative aggregations, including how many
       datasets drive the coherence-weighted gain.

Run:  python analysis/coherence_paired.py

"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR  # noqa: E402

N_BOOT = 10_000
RNG = np.random.default_rng(0)


def boot_ci(values: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Dataset-level bootstrap CI (each value is one dataset)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (float("nan"), float("nan"))
    means = [RNG.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def main() -> None:
    src = ANALYSIS_DIR / "consensus" / "coherence_per_dataset.csv"
    if not src.exists():
        raise SystemExit(f"missing {src} -- run analysis/consensus_coherence.py first")
    d = pd.read_csv(src)

    # Same validity filter as the paper's Table 1 caption: drop degenerate
    # single-concept partitions (their coherence ratio is undefined and the
    # implementation's 1e-10 floor turns them into ~1e8 blow-ups).
    n_degenerate = int((d.k_groups < 2).sum())
    d = d[d.k_groups >= 2]
    wide = d.groupby(["dataset", "condition"])["ratio"].mean().unstack()

    print("=" * 78)
    print("RQ4 COHERENCE: UNPAIRED (reproduces Table 1) vs DATASET-MATCHED")
    print("=" * 78)
    print(f"[dropped {n_degenerate} degenerate single-concept partition rows]\n")

    unp = pd.DataFrame({"mean": wide.mean(), "n": wide.count()}).sort_values("mean", ascending=False)
    lo_hi = {c: boot_ci(wide[c].dropna().values) for c in wide.columns}
    unp["ci_low"] = [lo_hi[c][0] for c in unp.index]
    unp["ci_high"] = [lo_hi[c][1] for c in unp.index]
    print("UNPAIRED (what the paper reports; note the varying n):")
    print(unp.round(3).to_string())

    cc = wide.dropna()
    print(f"\nPAIRED complete-case subset: n = {len(cc)} datasets "
          f"(of {len(wide)} total)")
    pair = pd.DataFrame({"mean": cc.mean()}).sort_values("mean", ascending=False)
    pair["ci_low"] = [boot_ci(cc[c].values)[0] for c in pair.index]
    pair["ci_high"] = [boot_ci(cc[c].values)[1] for c in pair.index]
    ranks = cc.rank(axis=1, ascending=False)
    pair["mean_rank"] = ranks.mean()
    pair["times_last"] = ranks.eq(ranks.max(axis=1), axis=0).sum()
    print(pair.round(3).to_string())

    if "Consensus" in pair.index:
        pos = list(pair.index).index("Consensus") + 1
        print(f"\n-> On matched datasets Consensus ranks {pos} of {len(pair)} by mean, "
              f"and {int(pair.loc['Consensus', 'mean_rank'].round(0))}-ish by mean per-dataset rank.")

    # Friedman across all conditions, complete cases
    fr = stats.friedmanchisquare(*[cc[c].values for c in cc.columns])
    print(f"\nFriedman across {len(cc.columns)} conditions on {len(cc)} datasets: "
          f"chi2 = {fr.statistic:.3f}, p = {fr.pvalue:.4f}")
    if fr.pvalue > 0.05:
        print("   -> no detectable difference between ANY conditions; a rank ordering")
        print("      of these six means is not a reportable finding.")

    # Pairwise vs Consensus, Holm-corrected
    print("\nPAIRED Consensus vs each single LLM (complete cases):")
    raw_t, raw_w, detail = {}, {}, {}
    for c in [x for x in cc.columns if x != "Consensus"]:
        diff = cc["Consensus"] - cc[c]
        pt = float(stats.ttest_rel(cc["Consensus"], cc[c]).pvalue)
        pw = float(stats.wilcoxon(cc["Consensus"], cc[c]).pvalue)
        raw_t[c], raw_w[c] = pt, pw
        detail[c] = (diff.mean(), int((diff >= 0).sum()), len(diff))
    ht, hw = holm(raw_t), holm(raw_w)
    print(f"{'condition':14s} {'diff':>8s} {'cons wins':>10s} {'t p':>8s} "
          f"{'t p_holm':>9s} {'wilc p':>8s} {'w p_holm':>9s}")
    rows = []
    for c in detail:
        dm, w, nn = detail[c]
        print(f"{c:14s} {dm:+8.4f} {w:>6d}/{nn:<3d} {raw_t[c]:8.3f} {ht[c]:9.3f} "
              f"{raw_w[c]:8.3f} {hw[c]:9.3f}")
        rows.append(dict(comparison=f"Consensus - {c}", mean_diff=dm, consensus_wins=w,
                         n=nn, t_p=raw_t[c], t_p_holm=ht[c], wilcoxon_p=raw_w[c],
                         wilcoxon_p_holm=hw[c]))

    # Consensus vs the best single LLM, per dataset (the claim in main.tex:522)
    singles = [c for c in cc.columns if c != "Consensus"]
    best_per_ds = cc[singles].max(axis=1)
    diff_best = cc["Consensus"] - best_per_ds
    lo, hi = boot_ci(diff_best.values)
    print(f"\nConsensus minus PER-DATASET-BEST single LLM: {diff_best.mean():+.4f} "
          f"95% CI [{lo:+.4f}, {hi:+.4f}]  (consensus >= best on "
          f"{int((diff_best >= 0).sum())}/{len(diff_best)})")

    # ---- alternative aggregations -----------------------------------------
    alt_file = ANALYSIS_DIR / "alternative_consensus" / "per_dataset.csv"
    if alt_file.exists():
        alt = pd.read_csv(alt_file)
        print("\n" + "=" * 78)
        print(f"ALTERNATIVE AGGREGATIONS on their own {len(alt)}-dataset subset")
        print("=" * 78)
        eq = alt["equal_weight_consensus"]
        cw = alt["coherence_weighted_consensus"]
        identical = int(np.isclose(eq, cw, rtol=0, atol=1e-12).sum())
        print(f"coherence-weighted == equal-weight on {identical}/{len(alt)} datasets")
        movers = alt.loc[~np.isclose(eq, cw, rtol=0, atol=1e-12),
                         ["dataset", "equal_weight_consensus", "coherence_weighted_consensus"]]
        if len(movers):
            print("datasets that actually move:")
            print(movers.round(3).to_string(index=False))
            print(f"-> the reported ~9% gain is driven by {len(movers)} dataset(s); "
                  f"excluding them the gain is 0.00%.")

        # coherence-weighted vs each single LLM on matched datasets
        sub = set(alt.dataset)
        w2 = wide[wide.index.isin(sub)]
        cwv = alt.set_index("dataset")["coherence_weighted_consensus"]
        print("\nPAIRED coherence-weighted consensus vs each single LLM:")
        for c in [x for x in w2.columns if x != "Consensus"]:
            j = pd.concat([cwv.rename("cw"), w2[c].rename("llm")], axis=1).dropna()
            if len(j) < 3:
                continue
            diff = j.cw - j.llm
            pw = float(stats.wilcoxon(j.cw, j.llm).pvalue)
            print(f"  vs {c:14s} n={len(j):3d} diff={diff.mean():+.4f} "
                  f"cw wins {int((diff >= 0).sum()):2d}/{len(j):<3d} wilcoxon p={pw:.3f}")

    out = ANALYSIS_DIR / "coherence_paired"
    out.mkdir(parents=True, exist_ok=True)
    unp.to_csv(out / "unpaired_means.csv")
    pair.to_csv(out / "paired_means_ranks.csv")
    pd.DataFrame(rows).to_csv(out / "pairwise_tests.csv", index=False)
    cc.to_csv(out / "complete_case_matrix.csv")
    with open(out / "friedman.txt", "w") as fh:
        fh.write(f"chi2={fr.statistic}\np={fr.pvalue}\nn_datasets={len(cc)}\n"
                 f"n_conditions={len(cc.columns)}\n")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
