"""
Test A — SNOMED Neighborhood Geometry (Logit Lens Variant)

Tests whether SNOMED ontological neighbors cluster together in residual stream space
across layers. Does NOT require new Modal extraction — uses existing layer .npy files.

Usage:
  python test_a_geometry.py \
    --extractions-dir extractions/ \
    --embeddings-dir embeddings/ \
    --snomed-csv snomed_1k.csv \
    --concept-index embeddings/concept_index.json \
    --output-dir results/test_a/
  python test_a_geometry.py ... --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

import utils.logging as log

MODULE = "test_a"
LAYERS = [20, 22, 24, 26, 28, 30]
N_UNRELATED = 10
csv.field_size_limit(10_000_000)


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class Concept:
    sctid: str
    preferred_term: str
    semantic_tag: str
    row_idx: int
    parents: list[str] = field(default_factory=list)       # preferred terms
    finding_site: list[str] = field(default_factory=list)
    morphology: list[str] = field(default_factory=list)
    causative_agent: list[str] = field(default_factory=list)
    siblings: list[str] = field(default_factory=list)      # filled in post-load


def parse_cell(v: str) -> list[str]:
    v = v.strip()
    if not v or v.lower() in ("null", "none", ""):
        return []
    return [x.strip() for x in v.split("|") if x.strip()]


# ── Loading ──────────────────────────────────────────────────────────────────

def load_concepts(csv_path: Path, concept_index: dict[str, str]) -> tuple[list[Concept], dict[str, int]]:
    """Returns (concepts_list, term_to_row) where term_to_row maps preferred_term -> row_idx."""
    sctid_to_row: dict[str, int] = {v: int(k) for k, v in concept_index.items()}
    term_to_row: dict[str, int] = {}
    concepts: list[Concept] = []

    with open(csv_path, encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            sctid = raw["sctid"].strip()
            if sctid not in sctid_to_row:
                continue
            row_idx = sctid_to_row[sctid]
            term = raw["preferred_term"].strip()
            c = Concept(
                sctid=sctid,
                preferred_term=term,
                semantic_tag=raw["semantic_tag"].strip(),
                row_idx=row_idx,
                parents=parse_cell(raw.get("parents", "")),
                finding_site=parse_cell(raw.get("finding_site", "")),
                morphology=parse_cell(raw.get("assoc_morphology", "")),
                causative_agent=parse_cell(raw.get("causative_agent", "")),
            )
            concepts.append(c)
            term_to_row[term.lower()] = row_idx

    # Build siblings: concepts sharing at least one parent
    parent_to_rows: dict[str, list[int]] = defaultdict(list)
    for c in concepts:
        for p in c.parents:
            parent_to_rows[p.lower()].append(c.row_idx)

    for c in concepts:
        sibling_rows: set[int] = set()
        for p in c.parents:
            for r in parent_to_rows[p.lower()]:
                if r != c.row_idx:
                    sibling_rows.add(r)
        row_to_term = {cc.row_idx: cc.preferred_term for cc in concepts}
        c.siblings = [row_to_term[r] for r in sibling_rows]

    log.info(MODULE, "load_concepts", f"Loaded {len(concepts)} concepts",
             n_with_parents=sum(1 for c in concepts if c.parents),
             n_with_siblings=sum(1 for c in concepts if c.siblings))
    return concepts, term_to_row


# ── Neighbor index resolution ─────────────────────────────────────────────────

def resolve_rows(terms: list[str], term_to_row: dict[str, int], exclude: int) -> list[int]:
    rows = []
    for t in terms:
        idx = term_to_row.get(t.lower())
        if idx is not None and idx != exclude:
            rows.append(idx)
    return rows


def get_unrelated(concept: Concept, all_concepts: list[Concept], n: int, rng: random.Random) -> list[int]:
    pool = [c.row_idx for c in all_concepts
            if c.row_idx != concept.row_idx and c.semantic_tag != concept.semantic_tag]
    if len(pool) < n:
        pool = [c.row_idx for c in all_concepts if c.row_idx != concept.row_idx]
    return rng.sample(pool, min(n, len(pool)))


# ── Cosine similarity ─────────────────────────────────────────────────────────

def cos_sim_batch(query: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """query: (D,), targets: (N, D) — both L2-normalized."""
    return targets @ query  # dot product = cosine similarity when normalized


# ── Main analysis ─────────────────────────────────────────────────────────────

def run_geometry(
    concepts: list[Concept],
    term_to_row: dict[str, int],
    extractions_dir: Path,
    output_dir: Path,
    dry_run: bool,
) -> dict:
    rng = random.Random(42)
    row_to_concept = {c.row_idx: c for c in concepts}

    coherence_by_layer: list[dict] = []
    relation_types = ["isa", "finding_site", "morphology", "causative_agent", "sibling"]
    semtag_coherence: dict[str, list[float]] = defaultdict(list)

    for layer in LAYERS:
        npy_path = extractions_dir / f"layer_{layer}.npy"
        if not npy_path.exists():
            log.warn(MODULE, "load_layer", f"Missing {npy_path}, skipping")
            continue

        H = np.load(str(npy_path)).astype(np.float32)
        H = np.nan_to_num(H, nan=0.0)
        H_n = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)

        if dry_run:
            log.info(MODULE, "dry_run", f"Layer {layer} loaded OK", shape=list(H.shape))
            continue

        per_rel_coherences: dict[str, list[float]] = defaultdict(list)
        all_coherences: list[float] = []

        for concept in concepts:
            i = concept.row_idx
            h_i = H_n[i]
            unrelated_rows = get_unrelated(concept, concepts, N_UNRELATED, rng)
            unrelated_sims = cos_sim_batch(h_i, H_n[unrelated_rows]).tolist() if unrelated_rows else [0.0]
            mean_unrelated = float(np.mean(unrelated_sims))

            rel_map = {
                "isa":             resolve_rows(concept.parents, term_to_row, i),
                "finding_site":    resolve_rows(concept.finding_site, term_to_row, i),
                "morphology":      resolve_rows(concept.morphology, term_to_row, i),
                "causative_agent": resolve_rows(concept.causative_agent, term_to_row, i),
                "sibling":         resolve_rows(concept.siblings, term_to_row, i),
            }

            all_neighbor_rows = list({r for rows in rel_map.values() for r in rows})
            if not all_neighbor_rows:
                continue

            overall_sim = float(np.mean(cos_sim_batch(h_i, H_n[all_neighbor_rows])))
            coherence = overall_sim - mean_unrelated
            all_coherences.append(coherence)
            semtag_coherence[concept.semantic_tag].append(coherence)

            for rel, rows in rel_map.items():
                if rows:
                    sim = float(np.mean(cos_sim_batch(h_i, H_n[rows])))
                    per_rel_coherences[rel].append(sim - mean_unrelated)

        mean_coh = float(np.mean(all_coherences)) if all_coherences else 0.0
        rel_means = {rel: round(float(np.mean(v)), 4) for rel, v in per_rel_coherences.items() if v}

        result = {
            "layer": layer,
            "mean_coherence": round(mean_coh, 4),
            "n_concepts_scored": len(all_coherences),
            **{f"{k}_coherence": v for k, v in rel_means.items()},
        }
        coherence_by_layer.append(result)

        log.result(MODULE, "layer_coherence", f"Layer {layer}",
                   layer=layer, mean_coherence=round(mean_coh, 4),
                   isa_coherence=rel_means.get("isa"),
                   findingsite_coherence=rel_means.get("finding_site"),
                   morphology_coherence=rel_means.get("morphology"),
                   n_concepts=len(all_coherences))

    # Semantic tag breakdown (across all layers)
    semtag_means = {tag: round(float(np.mean(v)), 4) for tag, v in semtag_coherence.items() if v}

    # Decision
    max_coherence = max((r["mean_coherence"] for r in coherence_by_layer), default=0.0)
    if max_coherence > 0.15:
        recommendation = "NEIGHBORHOOD_SIGNAL_EXISTS"
        reasoning = f"Peak mean coherence {max_coherence:.3f} > 0.15. Ontological structure present in residual stream."
    elif max_coherence > 0.05:
        recommendation = "WEAK_SIGNAL_INVESTIGATE_RELATIONS"
        reasoning = f"Peak coherence {max_coherence:.3f} between 0.05-0.15. Partial signal — check relation-specific breakdown."
    else:
        recommendation = "NO_GEOMETRIC_STRUCTURE_FOUND"
        reasoning = f"Peak coherence {max_coherence:.3f} < 0.05. No ontological geometry detected at these layers."

    summary = {
        "recommendation": recommendation,
        "reasoning": reasoning,
        "peak_coherence": round(max_coherence, 4),
        "peak_layer": max((r for r in coherence_by_layer), key=lambda x: x["mean_coherence"], default={}).get("layer"),
        "coherence_by_layer": coherence_by_layer,
        "coherence_by_semtag": semtag_means,
    }

    log.result(MODULE, "summary", recommendation, peak_coherence=round(max_coherence, 4), recommendation=recommendation)
    return summary


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extractions-dir", required=True, type=Path)
    parser.add_argument("--embeddings-dir", required=True, type=Path)
    parser.add_argument("--snomed-csv", required=True, type=Path)
    parser.add_argument("--concept-index", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for p in [args.extractions_dir, args.snomed_csv, args.concept_index]:
        if not p.exists():
            log.error(MODULE, "validate", f"Missing: {p}")
            sys.exit(1)

    concept_index: dict[str, str] = json.loads(args.concept_index.read_text())
    log.info(MODULE, "load_index", f"Concept index loaded", n=len(concept_index))

    concepts, term_to_row = load_concepts(args.snomed_csv, concept_index)

    if args.dry_run:
        log.info(MODULE, "dry_run", "Validating inputs only — no computation")
        run_geometry(concepts, term_to_row, args.extractions_dir, args.output_dir, dry_run=True)
        print("[DRY RUN] All inputs valid.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = run_geometry(concepts, term_to_row, args.extractions_dir, args.output_dir, dry_run=False)

    # Write outputs
    (args.output_dir / "coherence_by_layer.json").write_text(
        json.dumps(summary["coherence_by_layer"], indent=2))
    (args.output_dir / "coherence_by_semtag.json").write_text(
        json.dumps(summary["coherence_by_semtag"], indent=2))
    (args.output_dir / "test_a_summary.json").write_text(
        json.dumps(summary, indent=2))

    # Human-readable summary
    print("\n" + "=" * 60)
    print("TEST A — SNOMED NEIGHBORHOOD GEOMETRY")
    print("=" * 60)
    print(f"{'Layer':<10} {'Mean Coherence':>16} {'IS-A':>8} {'FindSite':>10} {'Morphol':>9}")
    print("-" * 60)
    for r in summary["coherence_by_layer"]:
        print(f"{r['layer']:<10} {r['mean_coherence']:>16.4f} "
              f"{r.get('isa_coherence', 0):>8.4f} "
              f"{r.get('finding_site_coherence', 0):>10.4f} "
              f"{r.get('morphology_coherence', 0):>9.4f}")
    print("=" * 60)
    print(f"\nRecommendation : {summary['recommendation']}")
    print(f"Reasoning      : {summary['reasoning']}\n")


if __name__ == "__main__":
    main()
