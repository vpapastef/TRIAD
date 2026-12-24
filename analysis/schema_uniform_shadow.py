#!/usr/bin/env python3
"""Uniform structured-output regeneration of the GPT-OSS conditions.

Only GPT-OSS 120B and GPT-OSS 20B receive API-level strict-schema enforcement on
Groq (concept_generator.GROQ_SCHEMA_MODELS); Llama 3.3, Llama 4 Scout and Qwen3
32B accept json_object only. Uniformity is therefore reachable only by levelling
DOWN: putting every backbone on json_object. This script re-generates the two
GPT-OSS conditions with strict schema disabled and everything else identical, so
that schema-enforcement mode can be separated from model identity.

SAFETY: writes to results/concepts_uniform_schema/, never to results/concepts/.
The main analysis pool is untouched, so the regenerated partitions can be compared
against it without overwriting anything.

Run:  python analysis/schema_uniform_shadow.py [--limit N]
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
OUT = _ROOT / "results" / "concepts_uniform_schema"
DATASETS_DIR = _ROOT / "datasets"


def feature_names(ds: str) -> list[str]:
    return json.loads((DATASETS_DIR / ds / "metadata.json").read_text())["feature_names"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="first N datasets only")
    args = ap.parse_args()

    # LEVEL DOWN: disable API-level strict schema for every model.
    cg.GROQ_SCHEMA_MODELS = set()
    print(f"GROQ_SCHEMA_MODELS patched to {cg.GROQ_SCHEMA_MODELS!r} "
          f"-> all models use json_object\n")

    keys = [k.strip() for k in settings.groq_api_keys.split(",") if k.strip()]
    if not keys:
        raise SystemExit("no GROQ_API_KEYS in .env")

    datasets = sorted(d.name for d in DATASETS_DIR.iterdir() if d.is_dir())
    if args.limit:
        datasets = datasets[: args.limit]

    tally = {}
    for model in MODELS:
        slug = cg.model_to_slug(model)
        gen = cg.ConceptGenerator(api_keys=keys, model=model, request_delay=1.0)
        ok = fail = 0
        for ds in datasets:
            feats = feature_names(ds)
            for seed in SEEDS:
                dest = OUT / ds / slug / f"seed_{seed}.json"
                if dest.exists():
                    ok += 1
                    continue
                try:
                    res = gen.generate(ds, feats, seed)
                except Exception as exc:  # noqa: BLE001
                    print(f"  {ds:<18} {slug:<28} seed {seed}: EXC {exc}")
                    fail += 1
                    continue
                if res.success:
                    res.save(dest)
                    ok += 1
                else:
                    fail += 1
                    print(f"  {ds:<18} {slug:<28} seed {seed}: INVALID {res.error}")
        tally[slug] = (ok, fail)
        print(f"\n{slug}: {ok} valid / {ok + fail} attempted\n")

    print("=" * 70)
    print("UNIFORM json_object COVERAGE (shadow)")
    print("=" * 70)
    for slug, (ok, fail) in tally.items():
        n = ok + fail
        print(f"  {slug:<32} {ok:>3}/{n:<4} ({ok / n:.0%})")
    print("\nSubmitted strict-schema coverage for comparison: "
          "GPT-OSS 120B 115/115 (100%), GPT-OSS 20B 114/115 (99%)")
    print(f"\nwritten to {OUT}  (results/concepts/ untouched)")


if __name__ == "__main__":
    main()
