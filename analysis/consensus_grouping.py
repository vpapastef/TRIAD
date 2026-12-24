#!/usr/bin/env python3
"""
Consensus Grouping.

Given N partitions from M foundation models x S seeds, build a consensus
feature grouping that aggregates the structural agreement across models.

Algorithm:
  1. Build d x d feature co-occurrence matrix M, where M_{ij} is the fraction
     of input partitions that place features i and j in the same group.
  2. Cluster features via hierarchical clustering with average linkage on the
     distance matrix (1 - M).
  3. Cut the dendrogram to produce K groups, where K = median number of groups
     across the input partitions.
  4. Emit the consensus partition as a standard ConceptResult-compatible JSON.

Output:
  results/concepts/{dataset}/consensus/consensus.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import model_to_slug

from utils import (
    CONCEPTS_DIR,
    SEEDS,
    get_all_datasets,
    load_metadata,
)


LLMS = [
    "groq:llama-3.3-70b-versatile",
    "groq:meta-llama/llama-4-scout-17b-16e-instruct",
    "groq:openai/gpt-oss-120b",
    "groq:openai/gpt-oss-20b",
    "groq:qwen/qwen3-32b",
]


def load_partition(dataset: str, seed: int, model: str) -> tuple[list[dict], dict[str, int]] | None:
    """Load a concept JSON and return (concepts, feature_to_group) or None."""
    slug = model_to_slug(model)
    path = CONCEPTS_DIR / dataset / slug / f"seed_{seed}.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    concepts = data.get("concepts", [])
    if not concepts:
        return None

    f2g: dict[str, int] = {}
    for idx, c in enumerate(concepts):
        for feat in c.get("features", []):
            f2g[feat] = idx
    return concepts, f2g


def normalize_feature_name(name: str) -> str:
    """Match the canonical feature name used in metadata."""
    return name.strip()


def load_all_partitions(dataset: str, feature_names: list[str]) -> list[dict[str, int]]:
    """Load every available partition for the dataset across LLMs and seeds."""
    partitions: list[dict[str, int]] = []
    feat_set = set(feature_names)
    feat_lower = {f.lower().replace(" ", "_"): f for f in feature_names}

    for model in LLMS:
        for seed in SEEDS:
            loaded = load_partition(dataset, seed, model)
            if loaded is None:
                continue
            _, f2g = loaded

            # Normalize feature names to match dataset metadata
            norm: dict[str, int] = {}
            for feat, g in f2g.items():
                if feat in feat_set:
                    norm[feat] = g
                else:
                    key = feat.lower().replace(" ", "_")
                    if key in feat_lower:
                        norm[feat_lower[key]] = g

            # Require at least 80% coverage of the feature set; otherwise skip
            if len(norm) < 0.8 * len(feature_names):
                continue

            partitions.append(norm)

    return partitions


def cooccurrence_matrix(
    partitions: list[dict[str, int]],
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the d x d co-occurrence matrix.

    M[i, j] = fraction of partitions that place features i and j in the same
    group, counted only over partitions where BOTH features are assigned.

    Returns (M, coverage) where coverage[i, j] is the number of partitions that
    contributed to M[i, j].
    """
    d = len(feature_names)
    same = np.zeros((d, d), dtype=np.float64)
    coverage = np.zeros((d, d), dtype=np.float64)

    for f2g in partitions:
        # Vector of group indices; -1 if feature missing
        labels = np.full(d, -1, dtype=int)
        for i, f in enumerate(feature_names):
            if f in f2g:
                labels[i] = f2g[f]

        assigned = labels >= 0
        for i in range(d):
            if not assigned[i]:
                continue
            for j in range(d):
                if not assigned[j]:
                    continue
                coverage[i, j] += 1
                if labels[i] == labels[j]:
                    same[i, j] += 1

    with np.errstate(divide="ignore", invalid="ignore"):
        M = np.where(coverage > 0, same / coverage, 0.0)
    np.fill_diagonal(M, 1.0)
    return M, coverage


def consensus_partition(
    M: np.ndarray,
    feature_names: list[str],
    target_k: int,
) -> np.ndarray:
    """Cluster features on the co-occurrence matrix.

    Uses average linkage on the distance matrix (1 - M). Cuts to produce
    exactly target_k groups.
    """
    d = len(feature_names)
    if d < 2:
        return np.zeros(d, dtype=int)

    # Distance matrix must be symmetric with zero diagonal
    D = 1.0 - M
    np.fill_diagonal(D, 0.0)
    # Clamp
    D = np.clip(D, 0.0, 1.0)
    D = 0.5 * (D + D.T)

    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method="average")

    target_k = max(1, min(target_k, d))
    labels = fcluster(Z, t=target_k, criterion="maxclust") - 1
    return labels


def ensure_min_group_size(
    labels: np.ndarray,
    M: np.ndarray,
    min_size: int = 2,
) -> np.ndarray:
    """Merge any singleton groups into the group with highest mean co-occurrence.

    Returns relabelled group indices that are contiguous starting from 0 and
    every group has >= min_size features.
    """
    labels = labels.copy()
    d = len(labels)

    while True:
        counts = Counter(labels.tolist())
        small = [g for g, c in counts.items() if c < min_size]
        if not small:
            break
        if len(counts) <= 1:
            break  # cannot merge further
        g = small[0]
        members = np.where(labels == g)[0]
        # Score all other groups by mean co-occurrence with this group's members
        other_groups = [og for og in counts if og != g]
        best_og = None
        best_score = -1.0
        for og in other_groups:
            og_members = np.where(labels == og)[0]
            if len(og_members) == 0:
                continue
            sub = M[np.ix_(members, og_members)]
            score = float(sub.mean()) if sub.size else 0.0
            if score > best_score:
                best_score = score
                best_og = og
        if best_og is None:
            break
        labels[labels == g] = best_og

    # Relabel contiguously
    unique = sorted(set(labels.tolist()))
    remap = {g: i for i, g in enumerate(unique)}
    return np.array([remap[g] for g in labels])


def median_k(partitions: list[dict[str, int]]) -> int:
    """Median number of groups across input partitions (floor)."""
    ks = []
    for f2g in partitions:
        if f2g:
            ks.append(len(set(f2g.values())))
    if not ks:
        return 3
    return int(np.median(ks))


def build_consensus_for_dataset(dataset: str) -> dict | None:
    """Build consensus partition for one dataset. Returns None if insufficient data."""
    meta = load_metadata(dataset)
    feature_names = [normalize_feature_name(f) for f in meta["feature_names"]]

    partitions = load_all_partitions(dataset, feature_names)
    if len(partitions) < 4:
        return None

    M, coverage = cooccurrence_matrix(partitions, feature_names)
    k = median_k(partitions)
    labels = consensus_partition(M, feature_names, target_k=k)
    labels = ensure_min_group_size(labels, M, min_size=2)

    # Build consensus concepts: one per unique label
    groups_by_label: dict[int, list[str]] = defaultdict(list)
    for i, feat in enumerate(feature_names):
        groups_by_label[int(labels[i])].append(feat)

    concepts = []
    for g_idx in sorted(groups_by_label.keys()):
        members = groups_by_label[g_idx]
        # Name each consensus group by majority-vote naming across input partitions
        name = _consensus_name(members, dataset, partitions) or f"Consensus_Group_{g_idx + 1}"
        concepts.append({
            "name": name,
            "features": members,
            "description": (
                f"Consensus group derived from {len(partitions)} input partitions "
                f"across {len(LLMS)} foundation models."
            ),
        })

    return {
        "dataset": dataset,
        "concepts": concepts,
        "reasoning": (
            f"Hierarchical average-linkage clustering on the feature co-occurrence "
            f"matrix aggregated from {len(partitions)} partitions "
            f"({len(LLMS)} LLMs x up to {len(SEEDS)} seeds). "
            f"Target K = {k} (median across input partitions)."
        ),
        "seed": 0,
        "model": "consensus:hierarchical-avg-linkage",
        "generated_at": "",
        "success": True,
        "n_input_partitions": len(partitions),
        "target_k": k,
    }


def _consensus_name(
    members: list[str],
    dataset: str,
    partitions: list[dict[str, int]],
) -> str | None:
    """Pick a name by finding the group in input partitions that most overlaps
    this consensus group's members, then using its original name."""
    # Load all concepts for each LLM/seed and pick the best-overlapping group name
    best_name = None
    best_overlap = 0.0
    member_set = set(members)

    for model in LLMS:
        for seed in SEEDS:
            loaded = load_partition(dataset, seed, model)
            if loaded is None:
                continue
            concepts, _ = loaded
            for c in concepts:
                feats = set(c.get("features", []))
                if not feats:
                    continue
                overlap = len(feats & member_set) / max(len(feats | member_set), 1)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_name = c.get("name")
    return best_name


def run():
    datasets = get_all_datasets()
    print(f"Building consensus groupings for {len(datasets)} datasets\n")

    built = 0
    skipped = 0
    for ds in datasets:
        result = build_consensus_for_dataset(ds)
        if result is None:
            print(f"  {ds:20s}  SKIPPED (insufficient partitions)")
            skipped += 1
            continue

        out_dir = CONCEPTS_DIR / ds / "consensus"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "consensus.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        n_concepts = len(result["concepts"])
        n_input = result["n_input_partitions"]
        sizes = [len(c["features"]) for c in result["concepts"]]
        print(
            f"  {ds:20s}  K={n_concepts} (from {n_input} partitions) "
            f"sizes={sizes}"
        )
        built += 1

    print(f"\nBuilt: {built}, Skipped: {skipped}")


if __name__ == "__main__":
    run()
