#!/usr/bin/env python3
"""Repeat the disagreement measurement under uniform structured-output settings.

Unequal schema constraints across the panel are a candidate confound for the failure
rates and the disagreement rate, so the measurement is repeated under uniform
settings. The two
GPT-OSS conditions are replaced by their json_object regenerations, so all five
backbones are on prompt-level schema enforcement, and the per-pair top-concept
disagreement rate is recomputed exactly as in the main analysis.

The detector, its TreeExplainer attributions, the anomaly selection, tau_J and the
aggregation are unchanged, so the only thing that differs from the headline number is
which partitions the two GPT-OSS conditions contribute.

Output: results/analysis/uniform_schema_disagreement/
"""
from __future__ import annotations

import json
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from utils import ANALYSIS_DIR, SEEDS, get_all_datasets  # noqa: E402
from triage_disagreement import (  # noqa: E402
    LLMS, LLM_SHORT, TOP_K, aggregate_shap_by_group, build_feature_to_group,
    load_concepts, load_data, model_to_slug,
)

ROOT = _HERE.parent
UNIF = ROOT / "results" / "concepts_uniform_schema"
SWAP = {"groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b"}
TAU_J = 0.5


def load_uniform(dataset: str, seed: int, model: str):
    """GPT-OSS from the json_object regeneration; the other three unchanged."""
    if model in SWAP:
        p = UNIF / dataset / model_to_slug(model) / f"seed_{seed}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text()).get("concepts", [])
    return load_concepts(dataset, seed, model)


def run(loader, label: str) -> pd.DataFrame:
    recs = []
    for ds in get_all_datasets():
        try:
            X, _, fc, ec, meta = load_data(ds)
        except Exception:  # noqa: BLE001
            continue
        parts = {}
        for seed in SEEDS:
            for m in LLMS:
                c = loader(ds, seed, m)
                if not c:
                    continue
                f2g = build_feature_to_group(c, fc)
                if len(f2g) < len(fc) * 0.8:
                    continue
                parts[(seed, m)] = (c, f2g)
        for seed in SEEDS:
            np.random.seed(seed)
            Xs = StandardScaler().fit_transform(X)
            cont = meta.get("anomaly_ratio", 0.1)
            if not (0 < cont < 0.5):
                cont = 0.1
            det = IForest(contamination=cont, random_state=seed, n_estimators=100)
            det.fit(Xs)
            top = np.argsort(det.decision_function(Xs))[-TOP_K:]
            try:
                sv = shap.TreeExplainer(det.detector_).shap_values(Xs[top])
            except Exception:  # noqa: BLE001
                continue
            avail = [m for m in LLMS if (seed, m) in parts]
            for ai, gi in enumerate(top):
                row = sv[ai]
                tops = {}
                for m in avail:
                    c, f2g = parts[(seed, m)]
                    g, _ = aggregate_shap_by_group(row, ec, fc, f2g, len(c))
                    tops[m] = {f for f, gg in f2g.items() if gg == g}
                for a, b in combinations(avail, 2):
                    s1, s2 = tops[a], tops[b]
                    j = 0.0 if not s1 or not s2 else len(s1 & s2) / len(s1 | s2)
                    recs.append(dict(condition=label, dataset=ds, seed=seed,
                                     anomaly_idx=int(gi), a=LLM_SHORT[a], b=LLM_SHORT[b],
                                     jaccard=j, disagree=bool(j < TAU_J)))
    return pd.DataFrame(recs)


def main() -> None:
    out = ANALYSIS_DIR / "uniform_schema_disagreement"
    out.mkdir(parents=True, exist_ok=True)
    uni = run(load_uniform, "uniform_json_object")
    uni.to_csv(out / "records.csv", index=False)

    base = pd.read_csv(ANALYSIS_DIR / "granularity_matched" / "per_pair_records.csv")
    base = base[base.arm == "cross_llm"]

    def macro(d):
        return d.groupby("dataset")["disagree"].mean().mean()

    print("PER-PAIR CROSS-MODEL DISAGREEMENT\n")
    print(f"  as reported (mixed schema modes) : {macro(base):.1%}   n = {len(base):,} comparisons")
    print(f"  uniform json_object for all five : {macro(uni):.1%}   n = {len(uni):,} comparisons")
    print(f"  difference                       : {(macro(uni)-macro(base))*100:+.1f} pp")

    # per-dataset paired comparison
    j = pd.concat([base.groupby("dataset")["disagree"].mean().rename("mixed"),
                   uni.groupby("dataset")["disagree"].mean().rename("uniform")], axis=1).dropna()
    from scipy import stats
    w = stats.wilcoxon(j["mixed"], j["uniform"])
    print(f"\n  paired over {len(j)} datasets: Wilcoxon p = {w.pvalue:.3f}"
          f"   (higher under uniform on {(j.uniform > j.mixed).sum()}/{len(j)})")
    j.to_csv(out / "per_dataset.csv")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
