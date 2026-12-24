#!/usr/bin/env python3
"""Failure-mode ablation: is Llama's singleton-collapse model-intrinsic or
prompt/temperature-sensitive?

For each of the three datasets where Llama 3.3 70B has zero valid seeds under
the main protocol (glass, shuttle, vertebral), we test:

(a) Temperature sweep: T=0 (baseline), T=0.1, T=0.3: does looser
    decoding escape the singleton attractor?

(b) Prompt sweep: the tightened prompt vs a hardened
    variant that includes a worked negative example explicitly forbidding the
    pattern Llama has been producing.

The result is a 2x3x3 grid of attempt counts that tells us whether the failure
is structural or attributable to prompt/decoding choices.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.utils import ANALYSIS_DIR, DATASETS_DIR, SEEDS, load_metadata

DATASETS = ["glass", "shuttle", "vertebral"]
TEMPERATURES = [0.0, 0.1, 0.3]
MODEL = "llama-3.3-70b-versatile"
BASE_URL = "https://api.groq.com/openai/v1/chat/completions"

import os
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
ENV: dict[str, str] = {}
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            ENV[k.strip()] = v.strip().strip('"').strip("'")
_groq = ENV.get("GROQ_API_KEYS") or os.environ.get("GROQ_API_KEYS", "")
GROQ_KEYS = [k.strip() for k in _groq.split(",") if k.strip()]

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

PROMPT_HARDENED = PROMPT_BASELINE + """

NEGATIVE EXAMPLE (do NOT produce output of this shape):
{{"concepts": [{{"name": "Optical_Properties", "features": ["refractive_index"], "description": "..."}}, {{"name": "Composition", "features": ["sodium", "magnesium", "aluminum", "silicon"], "description": "..."}}], "reasoning": "..."}}
The above is INVALID because "Optical_Properties" contains only one feature. Each concept must contain at least two features. If a single feature does not naturally pair with others, merge it into the most semantically related concept. Always re-check your output: every concept must list at least two features."""


def call_groq(prompt: str, temperature: float, seed: int, key: str, schema: dict) -> dict:
    """Call Groq with json_object mode plus prompt-embedded schema."""
    schema_str = json.dumps(schema, indent=2)
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt + f"\n\nRespond with ONLY a JSON object matching this schema:\n{schema_str}"}],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
    }
    r = requests.post(
        BASE_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=body,
        timeout=60,
    )
    if r.status_code != 200:
        return {"error": f"HTTP {r.status_code}: {r.text[:200]}"}
    text = r.json()["choices"][0]["message"]["content"]
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        return {"error": f"json parse: {e}"}


def validate(parsed: dict, feature_set: set[str]) -> tuple[bool, str]:
    if "error" in parsed:
        return False, parsed["error"]
    concepts = parsed.get("concepts") or []
    if not concepts:
        return False, "no concepts"
    seen = set()
    for c in concepts:
        feats = c.get("features") or []
        if len(feats) < 2:
            return False, f"singleton: {c.get('name', '?')} has {len(feats)} feature(s)"
        for f in feats:
            if f in seen:
                return False, f"duplicate: {f}"
            seen.add(f)
            if f not in feature_set:
                return False, f"hallucinated: {f}"
    if seen != feature_set:
        missing = feature_set - seen
        if missing:
            return False, f"missing features: {sorted(missing)[:3]}"
    return True, "ok"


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
                        "features": {"type": "array", "items": fs, "minItems": 2, "uniqueItems": True},
                        "description": {"type": "string"},
                    },
                    "required": ["name", "features", "description"],
                },
            },
            "reasoning": {"type": "string"},
        },
        "required": ["concepts", "reasoning"],
    }


def main():
    out_dir = Path(ANALYSIS_DIR) / "failure_mode_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    key_idx = 0

    for dataset in DATASETS:
        meta = load_metadata(dataset)
        feature_names = meta.get("feature_names") or list(__import__("pandas").read_csv(DATASETS_DIR / dataset / "data.csv").columns.drop("Class", errors="ignore"))
        feature_set = set(feature_names)
        schema = build_schema(feature_names)
        for prompt_label, prompt_template in [("baseline", PROMPT_BASELINE), ("hardened", PROMPT_HARDENED)]:
            prompt = prompt_template.format(
                dataset_name=dataset,
                feature_names=", ".join(feature_names),
            )
            for temp in TEMPERATURES:
                for seed in SEEDS:
                    key = GROQ_KEYS[key_idx % len(GROQ_KEYS)]
                    key_idx += 1
                    parsed = call_groq(prompt, temp, seed, key, schema)
                    ok, reason = validate(parsed, feature_set)
                    print(f"  {dataset} {prompt_label} T={temp} seed={seed}: {'OK' if ok else 'FAIL: ' + reason[:60]}")
                    rows.append({
                        "dataset": dataset,
                        "prompt": prompt_label,
                        "temperature": temp,
                        "seed": seed,
                        "valid": ok,
                        "failure_reason": "" if ok else reason,
                    })
                    time.sleep(2)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "all_attempts.csv", index=False)

    summary = (
        df.groupby(["dataset", "prompt", "temperature"])["valid"]
        .agg(success_rate="mean", n="count")
        .reset_index()
    )
    summary.to_csv(out_dir / "summary.csv", index=False)

    print("\n=== ABLATION SUMMARY ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
