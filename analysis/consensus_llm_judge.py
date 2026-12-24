#!/usr/bin/env python3
"""
LLM-as-Judge comparison: Consensus vs each single LLM on group-level
anomaly explanations (perceived quality).

For each dataset and top-K anomaly, we build 5 candidate group-level
explanations (4 single-LLM groupings + 1 consensus) over IForest + SHAP
values shared across all conditions. A fixed judge LLM rates each
explanation on three criteria (actionability, clarity, specificity) on
a 1-5 scale.

Design choices (to keep call budget reasonable):
  * Judge rates each explanation independently (5 calls per anomaly)
  * Top-K = 5 anomalies per dataset (balance breadth vs budget)
  * Seed 42 only for IForest + SHAP
  * Consensus uses its single consensus partition
  * Each single-LLM uses its seed-42 partition

Call budget: 23 datasets x 5 anomalies x 5 conditions = 575 calls.

Output:
  results/analysis/consensus/judge_records.csv
  results/analysis/consensus/judge_summary.csv
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import shap
from loguru import logger
from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils import model_to_slug

from utils import (
    ANALYSIS_DIR,
    CONCEPTS_DIR,
    DATASETS_DIR,
    get_all_datasets,
    load_metadata,
)

GROQ_BASE = "https://api.groq.com/openai/v1"
JUDGE_MODEL = "llama-3.3-70b-versatile"

LLMS = [
    "gemini:gemini-2.5-flash",
    "groq:llama-3.3-70b-versatile",
    "groq:openai/gpt-oss-120b",
    "groq:qwen/qwen3-32b",
]
LLM_SHORT = {
    "gemini:gemini-2.5-flash": "Gemini",
    "groq:llama-3.3-70b-versatile": "Llama",
    "groq:openai/gpt-oss-120b": "GPT-OSS",
    "groq:qwen/qwen3-32b": "Qwen",
}

TOP_K = 5
JUDGE_SEED = 42
IFOREST_SEED = 42


def get_api_keys() -> list[str]:
    env = PROJECT_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GROQ_API_KEYS="):
                return [k.strip() for k in line.split("=", 1)[1].split(",") if k.strip()]
    raise ValueError("Set GROQ_API_KEYS in .env")


def call_judge(prompt: str, api_keys: list[str], seed: int, max_retries: int = 10) -> dict:
    """Call Groq Llama with structured output; return parsed JSON or raise."""
    url = f"{GROQ_BASE}/chat/completions"
    schema_str = json.dumps({
        "type": "object",
        "properties": {
            "actionability": {"type": "integer"},
            "clarity": {"type": "integer"},
            "specificity": {"type": "integer"},
            "reasoning": {"type": "string"},
        },
        "required": ["actionability", "clarity", "specificity", "reasoning"],
    }, indent=2)

    full = prompt + f"\n\nRespond with ONLY a JSON object matching this schema:\n{schema_str}"
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": full}],
        "temperature": 0,
        "seed": seed,
        "max_tokens": 2048,
        "response_format": {"type": "json_object"},
    }

    n_keys = len(api_keys)
    key_idx = 0
    delay = 3.0

    for attempt in range(max_retries):
        time.sleep(delay)
        keys_tried = 0
        while keys_tried < n_keys:
            api_key = api_keys[(key_idx + keys_tried) % n_keys]
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=120)
                if r.status_code == 200:
                    text = r.json()["choices"][0]["message"]["content"]
                    s, e = text.find("{"), text.rfind("}") + 1
                    if s >= 0 and e > s:
                        return json.loads(text[s:e])
                    raise ValueError("No JSON in response")
                if r.status_code == 429:
                    keys_tried += 1
                    if keys_tried < n_keys:
                        time.sleep(1)
                        continue
                    wait = min(30 * (2 ** attempt), 120)
                    logger.warning(f"All keys rate limited, waiting {wait}s")
                    time.sleep(wait)
                    delay = min(delay * 1.5, 30.0)
                    break
                logger.warning(f"API {r.status_code}: {r.text[:120]}")
                time.sleep(5)
                break
            except Exception as e:
                logger.warning(f"Request failed: {e}")
                time.sleep(5)
                break
    raise RuntimeError("Judge call failed after retries")


def load_data(dataset: str):
    """Load dataset, preprocess (one-hot categoricals), impute NaNs."""
    meta = load_metadata(dataset)
    df = pd.read_csv(DATASETS_DIR / dataset / "data.csv")
    label_col = "target" if "target" in df.columns else ("label" if "label" in df.columns else None)
    feature_cols = [c for c in df.columns if c != label_col]
    X_df = df[feature_cols].copy()
    cat_cols = X_df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        X_df = pd.get_dummies(X_df, columns=cat_cols, drop_first=False)
    X = X_df.values.astype(float)
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    mask = np.isnan(X)
    if mask.any():
        X = X.copy()
        for j in range(X.shape[1]):
            X[mask[:, j], j] = col_means[j]
    return X, feature_cols, list(X_df.columns), meta


def load_concepts(dataset: str, model: str | None) -> list[dict] | None:
    if model is None:
        path = CONCEPTS_DIR / dataset / "consensus" / "consensus.json"
    else:
        slug = model_to_slug(model)
        path = CONCEPTS_DIR / dataset / slug / f"seed_{IFOREST_SEED}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f).get("concepts", [])


def build_feature_to_group(concepts: list[dict], feature_names: list[str]) -> dict[str, int]:
    f2g = {}
    f_lower = {f.lower().replace(" ", "_"): f for f in feature_names}
    for i, c in enumerate(concepts):
        for feat in c.get("features", []):
            if feat in feature_names:
                f2g[feat] = i
            else:
                key = feat.lower().replace(" ", "_")
                if key in f_lower:
                    f2g[f_lower[key]] = i
    return f2g


def aggregate_shap(shap_vals: np.ndarray, enc_cols: list[str], orig_cols: list[str],
                    f2g: dict[str, int], n_groups: int) -> np.ndarray:
    sums = np.zeros(n_groups)
    orig_set = set(orig_cols)
    for j, enc in enumerate(enc_cols):
        if enc in orig_set:
            parent = enc
        else:
            parent = None
            for o in orig_cols:
                if enc.startswith(o + "_"):
                    if parent is None or len(o) > len(parent):
                        parent = o
            if parent is None:
                continue
        g = f2g.get(parent)
        if g is not None:
            sums[g] += abs(shap_vals[j])
    total = sums.sum()
    if total == 0:
        return sums
    return sums / total


def format_explanation(concepts: list[dict], fractions: np.ndarray) -> str:
    """Produce a group-level explanation string for the judge."""
    ranked = sorted(enumerate(fractions), key=lambda x: -x[1])
    lines = []
    for g_idx, frac in ranked:
        if frac < 0.01:
            continue
        c = concepts[g_idx]
        feats = ", ".join(c.get("features", [])[:5])
        if len(c.get("features", [])) > 5:
            feats += ", ..."
        lines.append(
            f"- {c.get('name', f'Group {g_idx}')} ({100*frac:.0f}%): {feats}"
        )
    return "\n".join(lines)


def build_prompt(dataset: str, meta: dict, anomaly_score: float, explanation: str) -> str:
    n_features = meta.get("n_features", "?")
    description = meta.get("description", "").strip() or f"Tabular dataset {dataset}."
    return f"""You are a domain expert analyst evaluating a group-level explanation for an anomaly detection alert. Rate how useful this explanation is for making a triage decision.

DATASET: {dataset}
DESCRIPTION: {description}
NUMBER OF FEATURES: {n_features}
ANOMALY SCORE: {anomaly_score:.4f}

GROUP-LEVEL EXPLANATION (features partitioned into semantic groups; percentages are the fraction of SHAP attribution per group):

{explanation}

Rate this explanation on three criteria (1-5 scale; be strict; population average should be near 3):

ACTIONABILITY (1-5): Does it help you decide what to investigate?
  1 = No guidance. 3 = Some direction. 5 = Immediately clear what to do.

CLARITY (1-5): Easy to understand at a glance?
  1 = Confusing, cluttered. 3 = Understandable with effort. 5 = Crystal clear.

SPECIFICITY (1-5): Does it identify what makes THIS sample anomalous?
  1 = Generic. 3 = Somewhat specific. 5 = Precisely identifies the issue.

Give a short reasoning sentence. Do not compare to other explanations; rate this one on its own merits."""


def analyse_dataset(dataset: str, api_keys: list[str]) -> list[dict]:
    try:
        X, feature_cols, enc_cols, meta = load_data(dataset)
    except Exception as e:
        logger.warning(f"Skipping {dataset}: {e}")
        return []

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    contamination = meta.get("anomaly_ratio", 0.1)
    if contamination <= 0 or contamination >= 0.5:
        contamination = 0.1

    np.random.seed(IFOREST_SEED)
    iforest = IForest(contamination=contamination, random_state=IFOREST_SEED, n_estimators=100)
    iforest.fit(X_scaled)
    scores = iforest.decision_function(X_scaled)
    top_idx = np.argsort(scores)[-TOP_K:][::-1]

    try:
        explainer = shap.TreeExplainer(iforest.detector_)
        shap_vals = explainer.shap_values(X_scaled[top_idx])
    except Exception as e:
        logger.warning(f"SHAP failed on {dataset}: {e}")
        return []

    # Load all 5 partitions
    conditions = {}
    for m in LLMS:
        c = load_concepts(dataset, m)
        if c is None:
            continue
        f2g = build_feature_to_group(c, feature_cols)
        if len(f2g) < 0.8 * len(feature_cols):
            continue
        conditions[LLM_SHORT[m]] = (c, f2g)
    cons = load_concepts(dataset, None)
    if cons is not None:
        cons_f2g = build_feature_to_group(cons, feature_cols)
        conditions["Consensus"] = (cons, cons_f2g)

    if "Consensus" not in conditions or len(conditions) < 2:
        logger.warning(f"{dataset}: insufficient conditions ({list(conditions)})")
        return []

    records = []
    for a_i, orig_idx in enumerate(top_idx):
        sv = shap_vals[a_i]
        for cond_name, (concepts, f2g) in conditions.items():
            fractions = aggregate_shap(sv, enc_cols, feature_cols, f2g, len(concepts))
            explanation = format_explanation(concepts, fractions)
            prompt = build_prompt(dataset, meta, scores[orig_idx], explanation)
            try:
                rating = call_judge(prompt, api_keys, seed=JUDGE_SEED + a_i)
            except Exception as e:
                logger.warning(f"Judge failed {dataset}/{cond_name}/anom{a_i}: {e}")
                continue
            records.append({
                "dataset": dataset,
                "anomaly_rank": int(TOP_K - a_i),
                "condition": cond_name,
                "actionability": int(rating.get("actionability", 0)),
                "clarity": int(rating.get("clarity", 0)),
                "specificity": int(rating.get("specificity", 0)),
                "reasoning": rating.get("reasoning", ""),
            })
    return records


def run():
    api_keys = get_api_keys()
    datasets = get_all_datasets()

    out_dir = ANALYSIS_DIR / "consensus"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "judge_records.csv"

    existing = []
    done_datasets: set[str] = set()
    if out_csv.exists():
        existing_df = pd.read_csv(out_csv)
        existing = existing_df.to_dict("records")
        done_datasets = set(existing_df["dataset"].unique())
        print(f"Resuming: {len(done_datasets)} datasets already judged")

    all_records = list(existing)

    for ds in datasets:
        if ds in done_datasets:
            print(f"  [skip] {ds}")
            continue
        print(f"  [judge] {ds}")
        recs = analyse_dataset(ds, api_keys)
        if recs:
            all_records.extend(recs)
            pd.DataFrame(all_records).to_csv(out_csv, index=False)
            print(f"    {len(recs)} judgments saved")

    if not all_records:
        print("No judgments produced.")
        return

    df = pd.DataFrame(all_records)
    df["mean_score"] = df[["actionability", "clarity", "specificity"]].mean(axis=1)

    print("\n" + "=" * 64)
    print(f"JUDGE RATINGS ACROSS {df['dataset'].nunique()} DATASETS")
    print("=" * 64)
    summary = df.groupby("condition")[["actionability", "clarity", "specificity", "mean_score"]].mean()
    summary["n_ratings"] = df.groupby("condition").size()
    summary = summary.sort_values("mean_score", ascending=False)
    print(summary.to_string())

    summary.to_csv(out_dir / "judge_summary.csv")

    # Rank analysis: per (dataset, anomaly), rank conditions by mean_score
    wide = df.pivot_table(index=["dataset", "anomaly_rank"], columns="condition", values="mean_score")
    ranks = wide.rank(axis=1, ascending=False)
    rank_mean = ranks.mean().sort_values()
    print("\nMean rank per condition (1 = best):")
    for cond, r in rank_mean.items():
        print(f"  {cond:10s}  {r:.2f}")

    wins = (ranks == 1).sum()
    print("\nNumber of anomalies where each condition ranked FIRST:")
    for cond, n in wins.sort_values(ascending=False).items():
        print(f"  {cond:10s}  {int(n)}")

    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    run()
