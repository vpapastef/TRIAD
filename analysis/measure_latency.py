#!/usr/bin/env python3
"""Measure Groq concept-generation latency for the 5 main-panel LLMs.

Timing-only probe; does NOT save partition JSONs. Existing artifacts in
results/concepts/ remain untouched. Outputs a single CSV with one row per
(model, dataset, seed) call:

    results/analysis/latency/concept_generation_latency.csv
    columns: model, dataset, n_features, seed, elapsed_s, attempt_count,
             valid, error

Each cell uses the same prompt + schema-in-prompt + json_object response mode
that failure_mode_ablation.py uses for Llama 3.3 70B (the json_object path is
the lowest-common-denominator across the 5 panel models, so latencies are
comparable). Strict-schema mode is available for the GPT-OSS pair but not used
here; it would underestimate latency for those two relative to the others.

Run:
    uv run --no-sync python analysis/measure_latency.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.utils import ANALYSIS_DIR, DATASETS_DIR, load_metadata


# Representative datasets spanning feature-count range. Skip arrhythmia
# (d=279) because Qwen3 32B has a 413-byte request cap that excludes it.
DATASETS = ["wilt", "glass", "annthyroid", "breast_cancer", "covertype"]

# Three seeds per (model, dataset) gives n=15 measurements per model, enough
# for a stable median. Seeds match the panel.
SEEDS = [42, 123, 456]

# Sleep between successive calls to limit per-model TPM. Groq's free tier on
# the constrained models is 6000-8000 TPM; a typical call is ~500-1500 tokens.
# 8s gives 4-7 calls/min per model, comfortably under the limit.
INTER_CALL_DELAY = 8.0

# The 5 panel models. Slugs match Groq's API and the on-disk concept
# directory names (with "groq_" prefix + slashes -> underscores).
MODELS = [
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
]

BASE_URL = "https://api.groq.com/openai/v1/chat/completions"


# Env loading: API keys are read from .env at the repository root.
import os
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
ENV: dict[str, str] = {}
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            ENV[k.strip()] = v.strip().strip('"').strip("'")
# Allow env-var override
for k in ("GROQ_API_KEYS", "GROQ_API_KEY"):
    if k in os.environ:
        ENV[k] = os.environ[k]
GROQ_KEYS = [k.strip() for k in ENV["GROQ_API_KEYS"].split(",") if k.strip()]


# Prompt mirrors failure_mode_ablation.PROMPT_BASELINE (the same one used for
# the on-disk partition generation in the main study, as far as we can verify).
PROMPT_BASELINE = """You are a domain analyst partitioning the features of a tabular dataset into semantically coherent concept groups. The partition will be used to explain anomaly-detection alerts at the subsystem level.

Rules:
1. Use the feature names exactly as provided. Do not rename, translate, expand, abbreviate, or invent features.
2. Every feature must appear in exactly one concept. Do not drop features or list any feature twice.
3. Each concept must contain at least two features. Singleton concepts are forbidden; if a feature looks isolated, attach it to the nearest related concept.
4. Group features by their physical or domain meaning, not by their statistical suffix.
5. Pick a number of concepts appropriate to the feature count: 2-4 for fewer than 10 features, 3-6 for 10-50, 4-8 for more than 50.
6. Each concept name should be short, specific, and informative.

Worked example (Iris-style inputs):
Features: sepal_length, sepal_width, petal_length, petal_width
Output:
{{"concepts": [{{"name": "Sepal_Geometry", "features": ["sepal_length", "sepal_width"], "description": "Measurements of the sepal."}}, {{"name": "Petal_Geometry", "features": ["petal_length", "petal_width"], "description": "Measurements of the petal."}}], "reasoning": "The four features split cleanly into sepal and petal measurements."}}

Now do the same for the dataset below.

Dataset: {dataset_name}
Feature names: {feature_names}

Respond with the partition."""


def build_schema(feature_names: list[str]) -> dict:
    fs: dict = {"type": "string"}
    if len(feature_names) <= 50:
        fs["enum"] = list(feature_names)
    return {
        "type": "object",
        "properties": {
            "concepts": {
                "type": "array",
                "minItems": 2,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "features": {"type": "array", "minItems": 2, "items": fs},
                        "description": {"type": "string"},
                    },
                    "required": ["name", "features"],
                },
            },
            "reasoning": {"type": "string"},
        },
        "required": ["concepts"],
    }


def call_groq_timed(model: str, prompt: str, seed: int, key: str, schema: dict) -> tuple[float, dict, int]:
    """One call to Groq. Returns (elapsed_s, parsed_or_error_dict, http_status).

    Wall-clock elapsed includes connection + request + response + JSON parse.
    No retries here; caller decides retry policy.
    """
    schema_str = json.dumps(schema, indent=2)
    body = {
        "model": model,
        "messages": [
            {"role": "user",
             "content": prompt + f"\n\nRespond with ONLY a JSON object matching this schema:\n{schema_str}"}
        ],
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
    }
    t0 = time.perf_counter()
    try:
        r = requests.post(
            BASE_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=body,
            timeout=120,
        )
        elapsed = time.perf_counter() - t0
        status = r.status_code
        if status != 200:
            return elapsed, {"error": f"HTTP {status}: {r.text[:200]}"}, status
        text = r.json()["choices"][0]["message"]["content"]
        try:
            return elapsed, json.loads(text), status
        except json.JSONDecodeError as e:
            return elapsed, {"error": f"json parse: {e}"}, status
    except requests.RequestException as e:
        elapsed = time.perf_counter() - t0
        return elapsed, {"error": f"request exception: {e}"}, 0


def validate(parsed: dict, feature_set: set[str]) -> tuple[bool, str]:
    if "error" in parsed:
        return False, parsed["error"]
    concepts = parsed.get("concepts") or []
    if not concepts:
        return False, "no concepts"
    seen: set[str] = set()
    for c in concepts:
        feats = c.get("features") or []
        if len(feats) < 2:
            return False, f"singleton: {c.get('name','?')}"
        for f in feats:
            if f in seen:
                return False, f"duplicate: {f}"
            seen.add(f)
            if f not in feature_set:
                return False, f"hallucinated: {f}"
    if seen != feature_set:
        return False, f"missing: {sorted(feature_set - seen)[:3]}"
    return True, "ok"


def main():
    out_dir = ANALYSIS_DIR / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "concept_generation_latency.csv"

    rows = []
    key_idx = 0
    total_calls = len(MODELS) * len(DATASETS) * len(SEEDS)
    call_no = 0

    # Outer loop = seed/dataset, inner = model: spreads same-model calls across
    # the loop so no single model gets back-to-back hits (avoids per-model TPM
    # spikes). Per-call sleep is still applied as belt-and-braces.
    for seed in SEEDS:
        for dataset in DATASETS:
            meta = load_metadata(dataset)
            feature_names = meta.get("feature_names") or []
            if not feature_names:
                import pandas as pd
                feature_names = list(pd.read_csv(DATASETS_DIR / dataset / "data.csv", nrows=1).columns)
                feature_names = [c for c in feature_names if c.lower() not in {"class", "label", "y"}]
            schema = build_schema(feature_names)
            feature_set = set(feature_names)
            prompt = PROMPT_BASELINE.format(
                dataset_name=dataset,
                feature_names=", ".join(feature_names),
            )
            for model in MODELS:
                call_no += 1
                key = GROQ_KEYS[key_idx % len(GROQ_KEYS)]
                key_idx += 1
                elapsed, parsed, status = call_groq_timed(model, prompt, seed, key, schema)
                valid, reason = validate(parsed, feature_set)
                row = {
                    "model": model, "dataset": dataset,
                    "n_features": len(feature_names), "seed": seed,
                    "elapsed_s": round(elapsed, 4),
                    "http_status": status,
                    "valid": valid,
                    "error": reason if not valid else "",
                }
                rows.append(row)
                print(f"[{call_no:3d}/{total_calls}] s={seed:3d} {model:48s} {dataset:14s} "
                      f"d={len(feature_names):3d}  {elapsed:6.2f}s  HTTP={status}  "
                      f"{'OK' if valid else 'FAIL'}  {reason if not valid else ''}")
                time.sleep(INTER_CALL_DELAY)

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out_path}")

    # Group + compute medians. Exclude HTTP non-200 (rate limits, timeouts);
    # validation failures (singleton/duplicate/hallucinated content) still
    # represent a real completed call so we keep them.
    import statistics
    by_model: dict[str, list[float]] = {}
    by_model_all: dict[str, list[float]] = {}
    for r in rows:
        by_model_all.setdefault(r["model"], []).append(r["elapsed_s"])
        if r["http_status"] == 200:
            by_model.setdefault(r["model"], []).append(r["elapsed_s"])
    print("\n=== per-model elapsed (s), HTTP 200 only ===")
    print(f"{'model':50s}  n   median  mean   min    max")
    for m in MODELS:
        vals = by_model.get(m, [])
        if not vals:
            print(f"{m:50s}  0   (no successful calls)")
            continue
        print(f"{m:50s}  {len(vals):2d}  {statistics.median(vals):6.2f}  "
              f"{statistics.mean(vals):5.2f}  {min(vals):5.2f}  {max(vals):5.2f}")
    n_429 = sum(1 for r in rows if r["http_status"] != 200)
    print(f"\nTotal calls: {len(rows)}  non-200: {n_429}")


if __name__ == "__main__":
    main()
