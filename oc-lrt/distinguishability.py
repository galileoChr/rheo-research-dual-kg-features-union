"""
Compute per-concept clinical distinguishability scores for the 5k SNOMED subgraph.

For each concept, distinguishability = 1 - max_jaccard_overlap_with_any_other_concept,
where overlap is computed across all relationship types (IS-A, finding_site, morphology,
causative_agent) merged into a single flat set of relation values.

Uses a numpy binary-matrix approach for efficient O(n * vocab) computation instead of
naive O(n^2) Python loops.

Usage:
    python distinguishability.py [--snomed-json snomed_5k_strings.json] [--output ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LOCAL_ROOT = Path(__file__).parent
REL_KEYS = ["finding_site", "assoc_morphology", "causative_agent", "parents"]


def log(level: str, step: str, msg: str, **kw) -> None:
    import datetime
    rec = {"ts": datetime.datetime.utcnow().isoformat() + "Z",
           "level": level, "module": "distinguish", "step": step, "msg": msg}
    rec.update(kw)
    print(json.dumps(rec), file=sys.stderr, flush=True)


def parse_rel(val) -> set[str]:
    if val is None:
        return set()
    if isinstance(val, list):
        out: set[str] = set()
        for item in val:
            if item:
                out.update(v.strip() for v in str(item).split("|") if v.strip())
        return out
    if isinstance(val, str):
        return {v.strip() for v in val.split("|") if v.strip()}
    return set()


def build_fingerprints(concepts: list[dict]) -> list[dict]:
    fps = []
    for c in concepts:
        r = c.get("relations", {}) or {}
        fp = {key: parse_rel(r.get(key)) for key in REL_KEYS}
        fp["semantic_tag"] = c.get("semantic_tag", "")
        fp["all_rels"] = fp["finding_site"] | fp["assoc_morphology"] | fp["causative_agent"] | fp["parents"]
        fps.append(fp)
    return fps


def compute_jaccard_matrix(fingerprints: list[dict]) -> np.ndarray:
    """
    Build a binary concept × relation-value matrix, then compute the full
    Jaccard similarity matrix via dot product. Returns (n, n) float32 array.
    """
    # Build vocabulary of all unique relation values
    vocab: list[str] = sorted({v for fp in fingerprints for v in fp["all_rels"]})
    vocab_idx = {v: i for i, v in enumerate(vocab)}
    n, v = len(fingerprints), len(vocab)
    log("INFO", "vocab", f"Relation value vocabulary built", n_concepts=n, n_unique_values=v)

    # Binary matrix M: (n, vocab_size)
    M = np.zeros((n, v), dtype=np.int32)
    for i, fp in enumerate(fingerprints):
        for val in fp["all_rels"]:
            if val in vocab_idx:
                M[i, vocab_idx[val]] = 1

    log("INFO", "pairwise", f"Computing {n*(n-1)//2:,} pairs via matrix multiply",
        n_concepts=n, matrix_shape=[n, v])

    # Intersection counts: M @ M.T
    intersection = M @ M.T                             # (n, n) int32

    # Union: |A| + |B| - |A ∩ B|
    row_sums = M.sum(axis=1)                           # (n,)
    union = row_sums[:, None] + row_sums[None, :] - intersection  # (n, n)

    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard = np.where(union > 0, intersection.astype(np.float32) / union, 0.0)

    np.fill_diagonal(jaccard, 0.0)                     # exclude self
    return jaccard.astype(np.float32)


def main(args: argparse.Namespace) -> None:
    snomed_path = Path(args.snomed_json)
    out_path    = Path(args.output)

    log("INFO", "load", f"Loading {snomed_path}")
    concepts = json.loads(snomed_path.read_text())
    log("INFO", "load", f"Loaded {len(concepts)} concepts")

    fingerprints = build_fingerprints(concepts)

    # ── Pairwise Jaccard ─────────────────────────────────────────────────────
    jaccard = compute_jaccard_matrix(fingerprints)

    # ── Per-concept distinguishability ───────────────────────────────────────
    nn_idx     = np.argmax(jaccard, axis=1)                # index of most-similar neighbor
    nn_overlap = jaccard[np.arange(len(concepts)), nn_idx] # max overlap score
    dist_scores = 1.0 - nn_overlap

    # Count high-overlap neighbors (> 0.5)
    high_overlap_counts = (jaccard > 0.5).sum(axis=1)

    log("INFO", "done", "Distinguishability computed",
        mean_dist=round(float(dist_scores.mean()), 4),
        min_dist=round(float(dist_scores.min()), 4),
        max_dist=round(float(dist_scores.max()), 4))

    # ── Histogram ────────────────────────────────────────────────────────────
    bins = np.arange(0.0, 1.1, 0.1)
    counts, _ = np.histogram(dist_scores, bins=bins)
    hist = {f"bin_{bins[i]:.1f}_{bins[i+1]:.1f}": int(counts[i]) for i in range(len(counts))}
    log("RESULT", "histogram", "Distinguishability distribution", **hist)

    n_zero = int((dist_scores == 0.0).sum())
    n_high = int((dist_scores > 0.8).sum())
    print(f"\nDistinguishability histogram (n={len(concepts)}):")
    for k, v in hist.items():
        bar = "█" * (v // 10)
        print(f"  {k}: {v:5d}  {bar}")
    print(f"\n  Fully indistinguishable (dist=0.0): {n_zero}")
    print(f"  Highly unique (dist>0.8):           {n_high}")

    # Mean by semantic tag
    tags = sorted({c.get("semantic_tag", "") for c in concepts})
    print("\nMean distinguishability by semantic tag:")
    tag_means = {}
    for tag in tags:
        idxs = [i for i, c in enumerate(concepts) if c.get("semantic_tag") == tag]
        m = float(dist_scores[idxs].mean()) if idxs else 0.0
        tag_means[tag] = round(m, 4)
        print(f"  {tag:30s}: {m:.4f}  (n={len(idxs)})")
    log("RESULT", "by_tag", "Mean distinguishability by semantic tag", **tag_means)

    # ── Build output records ─────────────────────────────────────────────────
    nn_names = [concepts[i].get("preferred_term", "") for i in nn_idx]
    nn_sctids = [concepts[i].get("sctid", "") for i in nn_idx]

    records = []
    for i, c in enumerate(concepts):
        fp = fingerprints[i]
        records.append({
            "sctid":                  c.get("sctid", ""),
            "preferred_term":         c.get("preferred_term", ""),
            "semantic_tag":           c.get("semantic_tag", ""),
            "distinguishability":     round(float(dist_scores[i]), 6),
            "nearest_neighbor_sctid": nn_sctids[i],
            "nearest_neighbor_term":  nn_names[i],
            "nearest_neighbor_overlap": round(float(nn_overlap[i]), 6),
            "n_high_overlap_neighbors": int(high_overlap_counts[i]),
            "relationship_count":     len(fp["all_rels"]),
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2))
    log("INFO", "save", f"Saved {len(records)} records", path=str(out_path))
    print(f"\nSaved → {out_path}")

    # ── Top indistinguishable pairs ──────────────────────────────────────────
    print("\nTop 10 most-indistinguishable pairs (overlap > 0.9):")
    upper = np.triu(jaccard, k=1)
    flat_idx = np.argsort(upper.ravel())[-20:][::-1]
    shown = 0
    for flat in flat_idx:
        i, j = divmod(int(flat), len(concepts))
        score = jaccard[i, j]
        if score < 0.9:
            break
        print(f"  {score:.4f}  [{i:4d}] {concepts[i]['preferred_term'][:50]}")
        print(f"         [{j:4d}] {concepts[j]['preferred_term'][:50]}")
        fp_i = fingerprints[i]
        fp_j = fingerprints[j]
        shared = fp_i["all_rels"] & fp_j["all_rels"]
        print(f"         shared ({len(shared)}): {', '.join(sorted(shared)[:5])}")
        print()
        shown += 1
        if shown >= 10:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snomed-json", default=str(LOCAL_ROOT / "snomed_5k_strings.json"))
    parser.add_argument("--output",      default=str(LOCAL_ROOT / "results" / "distinguishability_scores.json"))
    main(parser.parse_args())
