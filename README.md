# TRIAD: Triage Disagreement in Concept-Based Anomaly Detection

Codebase that produces the headline statistics in *Foundation Model Choice as a Decision Risk: Triage Disagreement in Concept-Based Anomaly Detection*.

## What this codebase delivers

- The 25 tabular benchmarks used in the experiments (`datasets/`)
- The LLM-generated concept partitions for each (dataset, LLM, seed) cell (`results/concepts/`)
- Every analysis CSV the manuscript cites (`results/analysis/`)
- The Python module used to query LLMs for concept partitions (`triad/`)
- The full set of analysis scripts that produce every CSV (`analysis/`)

## Coverage

- 25 tabular benchmarks drawn from ADBench (UCI, OpenML, ODDS).
- 5 open-weight foundation models from 3 vendors: Llama 3.3 70B, Llama 4 Scout, GPT-OSS 120B, GPT-OSS 20B, Qwen3 32B (served via Groq).
- 5 seeds per (LLM, dataset) cell, giving 625 target partitions.
- Supplementary audit with Gemini 2.5 Flash (closed-weight).
- Detector-robustness check with OCSVM and ECOD on all 25 datasets.

## Installation

```bash
git clone https://github.com/vpapastef/TRIAD.git
cd TRIAD
uv sync
```

API keys for the LLM providers used in concept generation are read from the environment.

## Reproducing the headline numbers

Each analysis is a standalone module that reads from `results/concepts/` (and the cached SHAP records for triage analyses) and writes its outputs under `results/analysis/`.

```bash
# Cross-LLM agreement on the partition
python -m analysis.cross_llm_agreement

# Within-LLM seed-pair baseline
python -m analysis.within_llm_seed_variance

# Triage disagreement: name + feature + Jaccard at top-concept level
python -m analysis.triage_disagreement

# Within- vs cross-model top-concept disagreement (isolates FM choice from seed noise)
python analysis/within_llm_top_concept.py

# Decisive-feature containment among disagreeing pairs (dataset-clustered ~42% both / 89% either / 11% neither)
python analysis/decisive_feature_containment.py

# Paired within-vs-cross-LLM ARI difference (0.187, dataset-clustered CI, paired p)
python analysis/paired_ari_difference.py

# 95% bootstrap CIs on headline statistics
python -m analysis.bootstrap_cis

# Random null baselines (subset + partition)
python -m analysis.random_baseline
python -m analysis.random_partition_baseline

# Tau sensitivity sweep
python -m analysis.tau_sensitivity

# One-way variance decomposition
python -m analysis.variance_components

# Leave-one-dataset-out predictability (Ridge + RF)
python -m analysis.reliability_metric

# Consensus aggregation: coherence + LLM-as-judge + grouping diagnostics
python -m analysis.consensus_coherence
python -m analysis.consensus_grouping
python -m analysis.consensus_llm_judge
python -m analysis.alternative_consensus

# Detector swap on three representative datasets
python -m analysis.detector_robustness

# Per-LLM coverage + Llama prompt+temperature ablation
python -m analysis.failure_mode_counts
python -m analysis.failure_mode_ablation

# Closed-weight (Gemini) supplementary audit
python -m analysis.closed_weight_audit

# Top-K concept-count sensitivity
python -m analysis.concept_count_sensitivity

# Per-call latency for the LLM concept-generation step
python -m analysis.measure_latency
```

The triage-disagreement step trains Isolation Forest + computes TreeExplainer SHAP for every (dataset, seed) cell. Attributions are cached so repeat runs are fast.

## Headline numbers

| Claim | Value | Producing module |
|---|---|---|
| Mean feature-disagreement, per backbone pair | 38% (95% CI [29%, 48%]) | `granularity_matched_reanalysis.py` + `per_pair_cis.py` |
| Within-model seed baseline, per backbone pair | 21% (95% CI [16%, 26%]) | `granularity_matched_reanalysis.py` + `per_pair_cis.py` |
| Any-pair rollup (secondary; panel-size dependent) | 69.0% (95% CI [56.6%, 80.7%]) | `granularity_matched_reanalysis.py` |
| Mean cross-LLM ARI | 0.55 (95% CI [0.45, 0.64]) | `cross_llm_agreement.py` + `bootstrap_cis.py` |
| Within-LLM seed-pair ARI | 0.74 (95% CI [0.67, 0.80]) | `within_llm_seed_variance.py` + `bootstrap_cis.py` |
| Random-subset baseline (per-pair / any-pair) | 84.0% / 97.5% | `random_baseline_perpair.py` |
| Random-partition baseline (per-pair / any-pair) | 88.5% / 99.6% | `random_baseline_perpair.py` |
| LODO R² (Ridge / RF) | -0.99 / -0.28 | `reliability_metric.py` |
| Consensus mean coherence ratio (3.9% penalty vs best single) | 1.557 (vs 1.621) | `consensus_coherence.py` |
| Coherence-weighted consensus (1.7% gap) | 1.593 | `alternative_consensus.py` |
| Detector-robustness (IForest / OCSVM / ECOD) | 47% / 38% / 41% feature-disagreement | `detector_robustness.py` |
| Tau sensitivity, per-pair (tau = 0.3 / 0.5 / 0.7) | 26.5% / 38.4% / 54.4% | `granularity_matched_reanalysis.py` |
| Variance ICCs, per-pair (dataset / seed; one-way, not an additive partition) | 0.22 / 0.00 | `variance_components.py` |
| Gemini vs open-weight mean ARI | 0.57 | `closed_weight_audit.py` |
| Llama recovery on glass under hardened prompt | 12 of 15 | `failure_mode_ablation.py` |

## Repository layout

```
TRIAD/
├── LICENSE
├── README.md
├── pyproject.toml
├── triad/                         Core package
│   ├── __init__.py
│   ├── concept_generator.py       LLM-querying for concept partitions
│   └── config.py                  Centralised paths + constants
├── analysis/                      Analysis scripts (one module per question)
├── datasets/                      25 ADBench benchmarks
└── results/
    ├── concepts/                  LLM-generated partitions
    └── analysis/                  Producible CSVs + figures
```

## License

MIT. See `LICENSE`.
