#!/usr/bin/env python3
"""Temporal-drift control for the uniform-schema comparison.

The shadow run in schema_uniform_shadow.py regenerated GPT-OSS under json_object
today, and comparing those partitions to the released strict-schema partitions gave
ARI 0.58. That comparison confounds two things: the schema mode, and however much
the provider's model has drifted since the released partitions were generated.

This script regenerates GPT-OSS under its ORIGINAL strict-schema setting, now. That
yields three sets and separates the two effects:

    ARI(released strict, strict now)      = drift alone
    ARI(strict now, json_object now)      = SCHEMA MODE ALONE  <- the quantity we want
    ARI(released strict, json_object now) = drift + schema (the 0.58 already measured)

Only the third was previously available, which is why it could not be interpreted.

SAFETY: writes to results/concepts_strict_recheck/, never to results/concepts/.

Run:  python analysis/schema_drift_control.py [--datasets a,b,c]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from triad import concept_generator as cg  # noqa: E402
from triad.config import settings  # noqa: E402

MODELS = ["groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b"]
SEEDS = [42, 123, 456, 512, 789]
OUT = _ROOT / "results" / "concepts_strict_recheck"
DEFAULT = ["wilt", "glass", "pima_diabetes", "annthyroid", "breast_cancer"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DEFAULT))
    args = ap.parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    # NOTE: GROQ_SCHEMA_MODELS is left at its default, so GPT-OSS uses strict schema,
    # exactly as when the released partitions were generated.
    print(f"strict-schema models: {sorted(cg.GROQ_SCHEMA_MODELS)}")
    print(f"datasets: {datasets}\n")

    keys = [k.strip() for k in settings.groq_api_keys.split(",") if k.strip()]
    if not keys:
        raise SystemExit("no GROQ_API_KEYS")

    for model in MODELS:
        slug = cg.model_to_slug(model)
        gen = cg.ConceptGenerator(api_keys=keys, model=model, request_delay=1.0)
        ok = fail = 0
        for ds in datasets:
            feats = json.loads((_ROOT / "datasets" / ds / "metadata.json").read_text())["feature_names"]
            for seed in SEEDS:
                dest = OUT / ds / slug / f"seed_{seed}.json"
                if dest.exists():
                    ok += 1
                    continue
                try:
                    res = gen.generate(ds, feats, seed)
                except Exception as exc:  # noqa: BLE001
                    print(f"  {ds:<16} {slug:<28} seed {seed}: EXC {str(exc)[:70]}")
                    fail += 1
                    continue
                if res.success:
                    res.save(dest); ok += 1
                else:
                    fail += 1
                    print(f"  {ds:<16} {slug:<28} seed {seed}: INVALID")
        print(f"{slug}: {ok} valid / {ok+fail} attempted")
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
