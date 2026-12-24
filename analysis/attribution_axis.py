#!/usr/bin/env python3
"""

Attribution method as a second axis of triage disagreement.

The main analysis freezes the Isolation Forest detector and its TreeSHAP
attributions and varies only the LLM concept partition, so that top-concept churn
is attributable to the semantic layer alone. This script freezes the
concept partition (datasets/<name>/concepts.json) and the detector (seed 42,
main-analysis config) and varies the explainer over TreeSHAP, KernelSHAP, local
permutation and LIME.

It measures how far the analyst-facing top concept moves from the choice of
explainer alone, then decomposes analyst-signal variance into a partition axis and
an attribution axis, plus seed and residual terms.

Top-concept selection and the one-way ICC estimator are imported from
triage_disagreement.py (load_data, load_concepts, build_feature_to_group,
aggregate_shap_by_group: mean |attr| within a concept group -> argmax = top
concept) and variance_components.py (variance_components_oneway).

Output: results/analysis/attribution_axis/

Run:  python analysis/attribution_axis.py

"""
from __future__ import annotations

import json
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))

# main pipeline
from triage_disagreement import (  # noqa: E402
    LLMS,
    LLM_SHORT,
    TOP_K,
    load_data,
    load_concepts,
    build_feature_to_group,
    aggregate_shap_by_group,
)
from utils import SEEDS, get_all_datasets, DATASETS_DIR  # noqa: E402
from variance_components import variance_components_oneway  # noqa: E402

from lime.lime_tabular import LimeTabularExplainer  # noqa: E402

OUT = REPO / "results" / "analysis" / "attribution_axis"
OUT.mkdir(parents=True, exist_ok=True)
DET_SEED = 42                       # frozen IForest seed
EXPL_SEEDS = [42, 123, 456]         # RNG seeds for stochastic explainers
PART_SEED = 42                      # released-LLM partition seed for partition axis
KMEANS_BG = 25                      # KernelSHAP / background size
LIME_SAMPLES = 1000
PERM_R = 15                         # baseline draws for local-permutation occlusion
TAU_J = 0.5                         # triad's feature-set Jaccard disagreement threshold
EXPLAINERS = ["TreeSHAP", "KernelSHAP", "Permutation", "LIME"]


# Frozen detector (exactly triad's analyze_dataset fit) + frozen released partition
def fit_frozen_detector(X, meta, seed=DET_SEED):
    np.random.seed(seed)
    X_scaled = StandardScaler().fit_transform(X)
    contamination = meta.get("anomaly_ratio", meta.get("outlier_ratio", 0.1))
    if contamination <= 0 or contamination >= 0.5:
        contamination = 0.1
    iforest = IForest(contamination=contamination, random_state=seed, n_estimators=100)
    iforest.fit(X_scaled)
    scores = iforest.decision_function(X_scaled)
    top_k_idx = np.argsort(scores)[-TOP_K:]
    return iforest, X_scaled, top_k_idx


def load_released_concepts(dataset):
    """The FROZEN partition: the released consensus datasets/<name>/concepts.json."""
    with open(DATASETS_DIR / dataset / "concepts.json") as f:
        return json.load(f)["concepts"]


# The four attribution methods -> per-feature attribution matrix (n_inst, D)
def attr_treeshap(iforest, X_scaled, idx, seed):
    return np.asarray(shap.TreeExplainer(iforest.detector_).shap_values(X_scaled[idx]))


def attr_kernelshap(iforest, X_scaled, idx, seed):
    np.random.seed(seed)
    bg = shap.kmeans(X_scaled, min(KMEANS_BG, X_scaled.shape[0]))
    M = X_scaled.shape[1]
    ke = shap.KernelExplainer(iforest.detector_.decision_function, bg)
    nsamples = "auto" if M <= 10 else 1000
    vals = ke.shap_values(X_scaled[idx], nsamples=nsamples,
                          l1_reg=f"num_features({M})", silent=True)
    return np.asarray(vals)


def attr_permutation(iforest, X_scaled, idx, seed):
    """Local permutation / occlusion importance: replace feature j with a random
    training baseline value, magnitude = mean_r |f(x) - f(x_{j<-baseline})|.
    A non-Shapley attribution philosophy (no coalition averaging)."""
    rng = np.random.default_rng(seed)
    f = iforest.detector_.decision_function
    N, D = X_scaled.shape
    base_rows = X_scaled[rng.integers(0, N, size=PERM_R)]     # (R, D)
    out = np.zeros((len(idx), D))
    for i, ix in enumerate(idx):
        x = X_scaled[ix]
        fx = f(x.reshape(1, -1))[0]
        # build (D*R, D): for each feature j and baseline r, x with x_j replaced
        pert = np.repeat(x.reshape(1, -1), D * PERM_R, axis=0).reshape(D, PERM_R, D)
        for j in range(D):
            pert[j, :, j] = base_rows[:, j]
        fp = f(pert.reshape(D * PERM_R, D)).reshape(D, PERM_R)
        out[i] = np.abs(fx - fp).mean(axis=1)
    return out


def attr_lime(iforest, X_scaled, idx, seed):
    f = iforest.detector_.decision_function
    D = X_scaled.shape[1]
    ex = LimeTabularExplainer(
        X_scaled, mode="regression", discretize_continuous=False,
        feature_selection="none", random_state=seed,
    )
    out = np.zeros((len(idx), D))
    for i, ix in enumerate(idx):
        exp = ex.explain_instance(X_scaled[ix], f, num_features=D,
                                  num_samples=LIME_SAMPLES)
        le = exp.local_exp[list(exp.local_exp.keys())[0]]
        for fi, w in le:
            out[i, fi] = w
    return out


ATTR_FUNCS = {
    "TreeSHAP": attr_treeshap,
    "KernelSHAP": attr_kernelshap,
    "Permutation": attr_permutation,
    "LIME": attr_lime,
}
STOCHASTIC = {"KernelSHAP", "Permutation", "LIME"}  # TreeSHAP is exact/deterministic


# top concept (index) + its feature set, using triad's aggregate_shap_by_group
def top_group_and_features(attr_row, encoded_cols, feature_cols, f2g, concepts):
    top_g, _ = aggregate_shap_by_group(attr_row, encoded_cols, feature_cols,
                                       f2g, len(concepts))
    feats = frozenset(f for f, g in f2g.items() if g == top_g)
    return top_g, feats


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# Main per-dataset analysis
def analyze_dataset(dataset):
    try:
        X, y, feature_cols, encoded_cols, meta = load_data(dataset)
    except Exception as e:
        print(f"  skip {dataset}: load_data {e}")
        return None

    iforest, X_scaled, top_k_idx = fit_frozen_detector(X, meta)

    # FROZEN partition = released consensus concepts.json
    concepts = load_released_concepts(dataset)
    f2g = build_feature_to_group(concepts, feature_cols)
    if len(f2g) < len(feature_cols) * 0.8:
        print(f"  skip {dataset}: released partition covers "
              f"{len(f2g)}/{len(feature_cols)} features")
        return None

    # ---- attribution matrices: {explainer: {seed: (n_inst, D)}} -----------
    attr = {e: {} for e in EXPLAINERS}
    for e in EXPLAINERS:
        seeds = EXPL_SEEDS if e in STOCHASTIC else [DET_SEED]
        for s in seeds:
            try:
                attr[e][s] = ATTR_FUNCS[e](iforest, X_scaled, top_k_idx, s)
            except Exception as ex:
                print(f"  {dataset}: {e} seed {s} FAILED: {ex}")
    # drop explainers that produced nothing
    ok_expl = [e for e in EXPLAINERS if attr[e]]

    # ---- per-instance top concept (index) under each explainer @ seed 42 ---
    # point estimate = first seed; feature set of the top group.
    n_inst = len(top_k_idx)
    top_idx = {e: [] for e in ok_expl}     # concept index per instance
    top_set = {e: [] for e in ok_expl}     # top-group feature set per instance
    for e in ok_expl:
        s0 = DET_SEED if DET_SEED in attr[e] else sorted(attr[e])[0]
        for i in range(n_inst):
            g, feats = top_group_and_features(attr[e][s0][i], encoded_cols,
                                              feature_cols, f2g, concepts)
            top_idx[e].append(g)
            top_set[e].append(feats)

    # ---- ATTRIBUTION-AXIS metrics (frozen partition) ----------------------
    rows_pair = []     # per explainer-pair, per instance
    inst_flip = []     # per instance: did the 4 explainers disagree on top-1?
    inst_meanjac = []
    for i in range(n_inst):
        idxs = {e: top_idx[e][i] for e in ok_expl}
        sets = {e: top_set[e][i] for e in ok_expl}
        flip = len(set(idxs.values())) > 1
        inst_flip.append(flip)
        jacs = []
        for a, b in combinations(ok_expl, 2):
            jc = jaccard(sets[a], sets[b])
            jacs.append(jc)
            rows_pair.append(dict(
                dataset=dataset, instance=int(top_k_idx[i]),
                pair=f"{a} vs {b}",
                top1_flip=int(idxs[a] != idxs[b]),
                jaccard=jc,
                disagree=int(jc < TAU_J),
            ))
        inst_meanjac.append(float(np.mean(jacs)) if jacs else 1.0)

    # ---- within-explainer SEED floor (stochastic explainers) --------------
    seed_floor = []   # per stochastic explainer, per instance: self-flip across seeds
    for e in ok_expl:
        if e not in STOCHASTIC or len(attr[e]) < 2:
            continue
        seeds = sorted(attr[e])
        for i in range(n_inst):
            gs = []
            for s in seeds:
                g, _ = top_group_and_features(attr[e][s][i], encoded_cols,
                                              feature_cols, f2g, concepts)
                gs.append(g)
            seed_floor.append(dict(dataset=dataset, explainer=e,
                                   instance=int(top_k_idx[i]),
                                   self_flip=int(len(set(gs)) > 1)))

    # ---- PARTITION-AXIS (fixed explainer=TreeSHAP; vary 5 released LLMs) ---
    # reproduces the main analysis churn number on these instances, same rule.
    part_f2g = {}
    for m in LLMS:
        c = load_concepts(dataset, PART_SEED, m)
        if c is None:
            continue
        g = build_feature_to_group(c, feature_cols)
        if len(g) < len(feature_cols) * 0.8:
            continue
        part_f2g[m] = (c, g)
    part_rows = []
    if "TreeSHAP" in attr and len(part_f2g) >= 2:
        tv = attr["TreeSHAP"][DET_SEED]
        for i in range(n_inst):
            psets = {}
            for m, (c, g) in part_f2g.items():
                _, feats = top_group_and_features(tv[i], encoded_cols,
                                                  feature_cols, g, c)
                psets[m] = feats
            for m1, m2 in combinations(psets, 2):
                jc = jaccard(psets[m1], psets[m2])
                part_rows.append(dict(dataset=dataset, instance=int(top_k_idx[i]),
                                      disagree=int(jc < TAU_J), jaccard=jc))

    # ---- TWO-FACTOR grid: partition (5 LLM) x explainer (4) ---------------
    # analyst signal = top-group FEATURE SET (comparable across partitions).
    grid_rows = []   # pairwise records tagged by axis, for variance decomposition
    axis_A, axis_P = [], []   # per-instance attribution-only / partition-only disagreement
    parts = list(part_f2g.items())
    if len(parts) >= 2 and len(ok_expl) >= 2:
        for i in range(n_inst):
            # S[p][e] = top-group feature set
            S = {}
            for pm, (pc, pg) in parts:
                S[pm] = {}
                for e in ok_expl:
                    s0 = DET_SEED if DET_SEED in attr[e] else sorted(attr[e])[0]
                    _, feats = top_group_and_features(attr[e][s0][i], encoded_cols,
                                                      feature_cols, pg, pc)
                    S[pm][e] = feats
            # attribution-only: within each partition, vary explainer
            a_dis = []
            for pm, _ in parts:
                for e1, e2 in combinations(ok_expl, 2):
                    d = int(jaccard(S[pm][e1], S[pm][e2]) < TAU_J)
                    a_dis.append(d)
                    grid_rows.append(dict(dataset=dataset, instance=int(top_k_idx[i]),
                                          axis="attribution", disagree=d))
            # partition-only: within each explainer, vary partition
            p_dis = []
            for e in ok_expl:
                for (m1, _), (m2, _) in combinations(parts, 2):
                    d = int(jaccard(S[m1][e], S[m2][e]) < TAU_J)
                    p_dis.append(d)
                    grid_rows.append(dict(dataset=dataset, instance=int(top_k_idx[i]),
                                          axis="partition", disagree=d))
            axis_A.append(float(np.mean(a_dis)) if a_dis else 0.0)
            axis_P.append(float(np.mean(p_dis)) if p_dis else 0.0)

    return dict(
        dataset=dataset, n_inst=n_inst, ok_expl=ok_expl,
        pair_rows=rows_pair, inst_flip=inst_flip, inst_meanjac=inst_meanjac,
        seed_floor=seed_floor, part_rows=part_rows, grid_rows=grid_rows,
        axis_A=axis_A, axis_P=axis_P,
    )


def main():
    t0 = time.time()
    datasets = get_all_datasets()
    print(f"attribution axis over {len(datasets)} datasets | explainers={EXPLAINERS} | "
          f"TOP_K={TOP_K} | expl_seeds={EXPL_SEEDS}")

    all_pair, all_seed_floor, all_part, all_grid = [], [], [], []
    per_ds = []
    for ds in datasets:
        print(f"[{time.time()-t0:6.1f}s] {ds} ...", flush=True)
        r = analyze_dataset(ds)
        if r is None:
            continue
        all_pair += r["pair_rows"]
        all_seed_floor += r["seed_floor"]
        all_part += r["part_rows"]
        all_grid += r["grid_rows"]
        per_ds.append(dict(
            dataset=ds, n_inst=r["n_inst"], n_expl=len(r["ok_expl"]),
            attr_flip_rate=float(np.mean(r["inst_flip"])) if r["inst_flip"] else 0.0,
            mean_cross_expl_jaccard=float(np.mean(r["inst_meanjac"])) if r["inst_meanjac"] else 1.0,
            any_flip=int(any(r["inst_flip"])),
            partition_disagree_rate=(float(np.mean([x["disagree"] for x in r["part_rows"]]))
                                     if r["part_rows"] else np.nan),
            axis_A=float(np.mean(r["axis_A"])) if r["axis_A"] else np.nan,
            axis_P=float(np.mean(r["axis_P"])) if r["axis_P"] else np.nan,
        ))

    pair_df = pd.DataFrame(all_pair)
    floor_df = pd.DataFrame(all_seed_floor)
    part_df = pd.DataFrame(all_part)
    grid_df = pd.DataFrame(all_grid)
    ds_df = pd.DataFrame(per_ds)

    # ============ HEADLINE NUMBERS ============
    # attribution-axis top-1 concept flip rate (any of 4 explainers disagree)
    attr_flip_inst = float(np.mean([
        r for d in per_ds for r in [d["attr_flip_rate"]]  # dataset-mean already
    ])) if per_ds else 0.0
    # instance-level flip rate (pooled)
    n_flip_inst = int((ds_df["attr_flip_rate"] * ds_df["n_inst"]).sum())
    n_inst_tot = int(ds_df["n_inst"].sum())
    pooled_attr_flip = n_flip_inst / max(1, n_inst_tot)
    frac_ds_flip = float((ds_df["any_flip"] == 1).mean())
    mean_cross_jac = float(pair_df["jaccard"].mean())
    attr_disagree_rate = float(pair_df["disagree"].mean())      # pair-level Jaccard<0.5
    part_disagree_rate = float(part_df["disagree"].mean()) if len(part_df) else np.nan
    part_mean_jac = float(part_df["jaccard"].mean()) if len(part_df) else np.nan
    seed_floor_rate = float(floor_df["self_flip"].mean()) if len(floor_df) else np.nan

    # per explainer-pair table
    pair_tab = (pair_df.groupby("pair")
                .agg(top1_flip_rate=("top1_flip", "mean"),
                     disagree_rate_jac_lt_0p5=("disagree", "mean"),
                     mean_jaccard=("jaccard", "mean"),
                     n=("disagree", "size"))
                .reset_index()
                .sort_values("top1_flip_rate", ascending=False))

    # seed floor per stochastic explainer
    floor_tab = (floor_df.groupby("explainer")["self_flip"].mean().reset_index()
                 if len(floor_df) else pd.DataFrame())

    # ============ TWO-FACTOR DECOMPOSITION ============
    A = float(grid_df[grid_df.axis == "attribution"]["disagree"].mean()) if len(grid_df) else np.nan
    P = float(grid_df[grid_df.axis == "partition"]["disagree"].mean()) if len(grid_df) else np.nan
    share_attr = A / (A + P) if (A + P) > 0 else np.nan
    share_part = P / (A + P) if (A + P) > 0 else np.nan

    # literal mirror of triad's ICC estimator on the axis factor
    icc = {}
    if len(grid_df):
        for fac in ["axis", "dataset"]:
            vb, vw = variance_components_oneway(grid_df.assign(
                disagree=grid_df["disagree"].astype(float)), fac, "disagree")
            icc[fac] = dict(var_between=vb, var_within=vw,
                            var_explained_pct=100 * vb / max(1e-12, vb + vw))

    # leave-one-explainer-out: is attribution churn dominated by ONE explainer?
    loo = {}
    for drop in EXPLAINERS:
        sub = pair_df[~pair_df["pair"].str.contains(drop)]
        if len(sub):
            # recompute instance-level flip on remaining explainers
            loo[drop] = dict(pair_disagree_rate=float(sub["disagree"].mean()),
                             pair_top1_flip=float(sub["top1_flip"].mean()))

    # ============ GO / NO-GO ============
    crit_i = (frac_ds_flip >= 0.20) or (mean_cross_jac < 0.85)
    crit_ii = (not np.isnan(share_attr)) and (0.05 < share_attr < 0.95)
    # (iii): churn survives dropping the single most-disagreeing explainer
    #        AND attribution vs partition gives a genuine ordering (both nonzero, comparable)
    max_loo_drop = max((loo[d]["pair_top1_flip"] for d in loo), default=0.0)
    min_loo_drop = min((loo[d]["pair_top1_flip"] for d in loo), default=0.0)
    survives_drop = min_loo_drop > 0.02            # even worst-case drop leaves churn
    not_kernel_degenerate = True
    # detect degenerate KernelSHAP: if KernelSHAP flips vs everything ~always AND
    # its removal kills the effect -> degenerate-driven.
    if "KernelSHAP" in loo:
        without_k = loo["KernelSHAP"]["pair_top1_flip"]
        not_kernel_degenerate = without_k > 0.02
    crit_iii = survives_drop and not_kernel_degenerate and (P > 0) and (A > 0)

    go = crit_i and crit_ii and crit_iii

    summary = dict(
        config=dict(datasets=int(ds_df.shape[0]), explainers=EXPLAINERS,
                    top_k=TOP_K, det_seed=DET_SEED, expl_seeds=EXPL_SEEDS,
                    frozen_partition="released datasets/<name>/concepts.json",
                    partition_axis_seed=PART_SEED, n_instances_total=n_inst_tot),
        attribution_axis=dict(
            pooled_top1_flip_rate=pooled_attr_flip,
            frac_datasets_with_a_flip=frac_ds_flip,
            mean_cross_explainer_jaccard=mean_cross_jac,
            pairwise_disagree_rate_jaccard_lt_0p5=attr_disagree_rate,
            seed_floor_selfflip_rate=seed_floor_rate,
        ),
        partition_axis=dict(
            pairwise_disagree_rate_jaccard_lt_0p5=part_disagree_rate,
            mean_pairwise_jaccard=part_mean_jac,
            paper_reference="~19pp top-concept churn above a 21% within-model seed floor",
        ),
        two_factor_decomposition=dict(
            attribution_axis_disagree=A,
            partition_axis_disagree=P,
            share_attribution=share_attr,
            share_partition=share_part,
            icc_mirror=icc,
        ),
        leave_one_explainer_out=loo,
        go_no_go=dict(
            crit_i_nonneg_churn=bool(crit_i),
            crit_ii_clean_decomp=bool(crit_ii),
            crit_iii_not_restatement=bool(crit_iii),
            survives_worst_drop=bool(survives_drop),
            kernelshap_not_degenerate=bool(not_kernel_degenerate),
            DECISION="GO" if go else "NO-GO",
        ),
    )

    OUT.joinpath("summary.json").write_text(json.dumps(summary, indent=2, default=float))
    pair_tab.to_csv(OUT / "explainer_pair_table.csv", index=False)
    ds_df.to_csv(OUT / "per_dataset.csv", index=False)
    if len(floor_tab):
        floor_tab.to_csv(OUT / "seed_floor_by_explainer.csv", index=False)
    pair_df.to_csv(OUT / "attribution_pair_records.csv", index=False)
    part_df.to_csv(OUT / "partition_axis_records.csv", index=False)
    grid_df.to_csv(OUT / "two_factor_grid_records.csv", index=False)

    # ============ CONSOLE SUMMARY ============
    def pct(x):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"
    print("\n" + "=" * 72)
    print("ATTRIBUTION AS A SECOND AXIS OF TRIAGE DISAGREEMENT")
    print("=" * 72)
    print(f"datasets={ds_df.shape[0]}  instances={n_inst_tot}  explainers={EXPLAINERS}")
    print("\n-- ATTRIBUTION AXIS (partition + detector FROZEN) --")
    print(f"  pooled top-1 concept FLIP rate (>=1 of 4 explainers differ): {pct(pooled_attr_flip)}")
    print(f"  fraction of datasets with >=1 flipped top concept          : {pct(frac_ds_flip)}")
    print(f"  mean cross-explainer top-group Jaccard                     : {mean_cross_jac:.3f}")
    print(f"  pairwise disagree rate (Jaccard<0.5, triad's rule)         : {pct(attr_disagree_rate)}")
    print(f"  within-explainer SEED floor (stochastic self-flip)         : {pct(seed_floor_rate)}")
    print("\n-- PARTITION AXIS (explainer=TreeSHAP FROZEN, vary 5 released LLMs) --")
    print(f"  pairwise disagree rate (Jaccard<0.5)                       : {pct(part_disagree_rate)}")
    print(f"  mean pairwise Jaccard                                       : {part_mean_jac:.3f}")
    print("\n-- PER EXPLAINER-PAIR --")
    print(pair_tab.to_string(index=False))
    if len(floor_tab):
        print("\n-- SEED FLOOR by stochastic explainer --")
        print(floor_tab.to_string(index=False))
    print("\n-- TWO-FACTOR DECOMPOSITION (analyst-signal disagreement) --")
    print(f"  attribution-axis disagreement : {pct(A)}")
    print(f"  partition-axis disagreement   : {pct(P)}")
    print(f"  SHARE attribution : partition  = {share_attr:.2f} : {share_part:.2f}")
    for fac, v in icc.items():
        print(f"  ICC[{fac}] var_explained = {v['var_explained_pct']:.1f}%")
    print("\n-- LEAVE-ONE-EXPLAINER-OUT (top-1 flip on remaining pairs) --")
    for d, v in loo.items():
        print(f"  drop {d:12s}: pairwise top1-flip={v['pair_top1_flip']:.1%}  "
              f"disagree={v['pair_disagree_rate']:.1%}")
    print("\n" + "=" * 72)
    print(f"  crit(i)  non-negligible churn      : {crit_i}")
    print(f"  crit(ii) clean 2-axis decomposition: {crit_ii}  (share_attr={share_attr:.2f})")
    print(f"  crit(iii) not a mere restatement   : {crit_iii}")
    print(f"\n  DECISION: {'GO' if go else 'NO-GO'}")
    print("=" * 72)
    print(f"\nsaved -> {OUT}/summary.json  (+ csv tables)   [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
