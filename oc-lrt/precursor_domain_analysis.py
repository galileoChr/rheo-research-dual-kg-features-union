"""
Domain-similarity analysis of early-layer OMP precursors for the 110 concepts
that successfully emerge at layer 26 in held-out CV traces.

For each of the 110 emerged concepts, check whether the OMP-active concepts
at layers 20 and 22 are in the same clinical domain as the target — even if
not direct IS-A ancestors.

"Same clinical domain" is measured three ways:
  1. SNOMED embedding cosine similarity (vs random baseline)
  2. Shared relation values (finding_site, assoc_morphology, causative_agent)
  3. Same semantic_tag

Outputs:
  results/cv/precursor_domain_analysis.json
  results/cv/precursor_examples.json  — 10 examples with full detail

Usage:
    python precursor_domain_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

LOCAL_ROOT = Path(__file__).parent
EARLY_LAYERS = ["20", "22"]
RNG = np.random.default_rng(42)


def load_normalize(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)


def relation_vals(c: dict) -> set[str]:
    REL_KEYS = ["finding_site", "assoc_morphology", "causative_agent"]
    r = c.get("relations", {}) or {}
    vals: set[str] = set()
    for key in REL_KEYS:
        v = r.get(key)
        if not v:
            continue
        if isinstance(v, list):
            for x in v:
                vals.update(str(x).strip().split("|"))
        elif isinstance(v, str):
            vals.update(v.strip().split("|"))
    return {x for x in vals if x}


def main() -> None:
    out_dir = LOCAL_ROOT / "results" / "cv"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    concepts = json.loads((LOCAL_ROOT / "snomed_5k_strings.json").read_text())
    D_n = load_normalize(LOCAL_ROOT / "embeddings_5k" / "embeddings_clinical.npy")
    traces = json.loads((LOCAL_ROOT / "results" / "cv" / "traces" / "traces.json").read_text())

    sctid_to_idx = {c.get("sctid", ""): i for i, c in enumerate(concepts)}
    n = len(concepts)

    # ── Filter to 110 concepts that emerge at layer 26 ───────────────────────
    emerged = [t for t in traces if t.get("emergence_layer") == 26]
    print(f"Concepts emerged at layer 26: {len(emerged)}")

    # ── Baseline: random pair cosine similarity ───────────────────────────────
    idx_a = RNG.integers(0, n, size=5000)
    idx_b = RNG.integers(0, n, size=5000)
    baseline_cos = float(np.mean((D_n[idx_a] * D_n[idx_b]).sum(axis=1)))
    baseline_std = float(np.std((D_n[idx_a] * D_n[idx_b]).sum(axis=1)))
    print(f"Random baseline cos_sim: {baseline_cos:.4f} ± {baseline_std:.4f}")

    # ── Per-concept analysis ─────────────────────────────────────────────────
    precursor_cos_sims: list[float] = []     # cos_sim(target, each precursor)
    shared_rel_fracs:   list[float] = []     # fraction of precursors sharing ≥1 relation val
    same_tag_fracs:     list[float] = []     # fraction sharing same semantic_tag
    target_indices:     list[int]   = []

    examples: list[dict] = []

    for trace in emerged:
        target_sctid = trace["sctid"]
        ti = sctid_to_idx.get(target_sctid)
        if ti is None:
            continue
        target_indices.append(ti)

        target_vec  = D_n[ti]
        target_rels = relation_vals(concepts[ti])
        target_tag  = concepts[ti].get("semantic_tag", "")

        precursor_sctids: list[str] = []
        for layer in EARLY_LAYERS:
            for entry in trace["layers"].get(layer, []):
                s = entry["sctid"]
                if s != target_sctid and s not in precursor_sctids:
                    precursor_sctids.append(s)

        if not precursor_sctids:
            continue

        cos_sims: list[float] = []
        shared_rel: list[int] = []
        same_tag:   list[int] = []
        precursor_details: list[dict] = []

        for s in precursor_sctids:
            pi = sctid_to_idx.get(s)
            if pi is None:
                continue
            cos = float((target_vec * D_n[pi]).sum())
            prec_rels = relation_vals(concepts[pi])
            shared = bool(target_rels & prec_rels)
            stag = int(concepts[pi].get("semantic_tag", "") == target_tag)

            cos_sims.append(cos)
            shared_rel.append(int(shared))
            same_tag.append(stag)

            precursor_details.append({
                "sctid": s,
                "term":  concepts[pi].get("preferred_term", ""),
                "tag":   concepts[pi].get("semantic_tag", ""),
                "cos_sim_to_target": round(cos, 4),
                "shared_relation_vals": sorted(target_rels & prec_rels)[:5],
                "same_tag": bool(stag),
            })

        if cos_sims:
            precursor_cos_sims.extend(cos_sims)
            shared_rel_fracs.append(float(np.mean(shared_rel)))
            same_tag_fracs.append(float(np.mean(same_tag)))

        if len(examples) < 10:
            examples.append({
                "target_sctid":  target_sctid,
                "target_term":   trace["preferred_term"],
                "target_tag":    target_tag,
                "target_relations": sorted(target_rels)[:6],
                "emergence_layer": trace["emergence_layer"],
                "target_weight_at_26": trace["target_weights_by_layer"].get("26", 0),
                "precursors": precursor_details,
                "mean_cos_sim": round(float(np.mean(cos_sims)), 4) if cos_sims else None,
                "shared_rel_frac": round(float(np.mean(shared_rel)), 4) if shared_rel else None,
                "same_tag_frac": round(float(np.mean(same_tag)), 4) if same_tag else None,
            })

    # ── Aggregate ────────────────────────────────────────────────────────────
    mean_prec_cos   = float(np.mean(precursor_cos_sims)) if precursor_cos_sims else 0.0
    std_prec_cos    = float(np.std(precursor_cos_sims))  if precursor_cos_sims else 0.0
    mean_shared_rel = float(np.mean(shared_rel_fracs))   if shared_rel_fracs  else 0.0
    mean_same_tag   = float(np.mean(same_tag_fracs))     if same_tag_fracs    else 0.0

    # Signal-to-noise: how much higher is precursor cos than random?
    lift = (mean_prec_cos - baseline_cos) / (baseline_std + 1e-8)

    result = {
        "n_emerged_at_26":           len(emerged),
        "n_with_precursors":         len(same_tag_fracs),
        "baseline_cos_sim":          round(baseline_cos, 6),
        "baseline_cos_std":          round(baseline_std, 6),
        "precursor_mean_cos_sim":    round(mean_prec_cos, 6),
        "precursor_std_cos_sim":     round(std_prec_cos, 6),
        "cos_lift_over_baseline_sd": round(lift, 4),
        "mean_shared_relation_frac": round(mean_shared_rel, 4),
        "mean_same_tag_frac":        round(mean_same_tag, 4),
        "interpretation": {
            "cos_lift": (
                "early-layer precursors are semantically similar to the target"
                if lift > 1.0 else
                "early-layer precursors are not more similar to the target than random"
            ),
            "shared_rel": (
                f"{mean_shared_rel*100:.1f}% of early-layer concepts share at least one "
                "clinical relation (finding_site, morphology, or causative_agent) with the target"
            ),
            "same_tag": (
                f"{mean_same_tag*100:.1f}% of early-layer concepts share the same SNOMED "
                "semantic tag as the target"
            ),
        },
    }

    print(f"\n--- Results ---")
    print(f"Baseline random cos_sim:    {baseline_cos:.4f} ± {baseline_std:.4f}")
    print(f"Precursor mean cos_sim:     {mean_prec_cos:.4f} ± {std_prec_cos:.4f}")
    print(f"Lift over baseline (σ):     {lift:.2f}σ")
    print(f"Shared relation val frac:   {mean_shared_rel:.4f}  ({mean_shared_rel*100:.1f}%)")
    print(f"Same semantic tag frac:     {mean_same_tag:.4f}  ({mean_same_tag*100:.1f}%)")

    (out_dir / "precursor_domain_analysis.json").write_text(json.dumps(result, indent=2))
    (out_dir / "precursor_examples.json").write_text(json.dumps(examples, indent=2))
    print(f"\nSaved → {out_dir}/precursor_domain_analysis.json")
    print(f"Saved → {out_dir}/precursor_examples.json")


if __name__ == "__main__":
    main()
