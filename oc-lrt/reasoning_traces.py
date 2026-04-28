"""
Multi-layer SNOMED reasoning traces across Gemma 2 9B transformer depth.

For each of 5000 concepts, at each of 6 layers (20, 22, 24, 26, 28, 30):
  1. Load isolation extraction hidden state
  2. Project to SNOMED embedding space via per-layer W matrix
  3. Sparse decompose via OMP (k=10)
  4. Record active SNOMED concepts and weights

Default mode uses full-dataset W matrices (in-sample — fast but biased).

--cv-mode uses fold-specific W matrices: each concept is projected only
through the W that was fitted without seeing it. This gives out-of-sample
emergence distributions comparable to sparse_decompose.py accuracy numbers.

Outputs:
  results/traces/traces.json        — all 5000 traces (sctid, per-layer active concepts)
  results/traces_cv/traces.json     — cv-mode output (if --cv-mode)
  results/trace_analysis/           — emergence_distribution, layer_24_dip, precursor, summary
  results/trace_analysis_cv/        — same, cv-mode

Usage:
    python reasoning_traces.py [--k 10] [options]
    python reasoning_traces.py --cv-mode [--k 10] [options]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LOCAL_ROOT = Path(__file__).parent
LAYERS     = [20, 22, 24, 26, 28, 30]
EMERGE_THRESHOLD = 0.1   # weight > this = concept "active" at a layer
N_FOLDS = 5


def log(level: str, step: str, msg: str, **kw) -> None:
    import datetime
    rec = {"ts": datetime.datetime.now(datetime.timezone.utc).isoformat() + "Z",
           "level": level, "module": "traces", "step": step, "msg": msg}
    rec.update(kw)
    print(json.dumps(rec), file=sys.stderr, flush=True)


def load_normalize(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)


def omp_batch_gram(gram: np.ndarray, Xy: np.ndarray, k: int) -> np.ndarray:
    """OMP via precomputed Gram. Returns coef (n_atoms, n_signals)."""
    from sklearn.linear_model import orthogonal_mp_gram
    return orthogonal_mp_gram(gram, Xy, n_nonzero_coefs=k, copy_Gram=False, copy_Xy=False)


def build_ancestor_sets(concepts: list[dict], hops: int = 2) -> list[set[str]]:
    """BFS up IS-A parents for each concept up to `hops` levels."""
    sctid_to_idx = {c.get("sctid", ""): i for i, c in enumerate(concepts)}
    parent_lists: list[list[str]] = []
    for c in concepts:
        r = c.get("relations", {}) or {}
        parents_raw = r.get("parents", "")
        if isinstance(parents_raw, list):
            parent_lists.append([str(p).strip() for p in parents_raw if p])
        elif isinstance(parents_raw, str) and parents_raw:
            parent_lists.append([p.strip() for p in parents_raw.split("|") if p.strip()])
        else:
            parent_lists.append([])

    ancestor_sets: list[set[str]] = []
    for i in range(len(concepts)):
        visited: set[str] = set()
        # BFS limited to `hops` levels
        frontier = list(parent_lists[i])
        for _ in range(hops):
            next_frontier: list[str] = []
            for p in frontier:
                if p in visited:
                    continue
                visited.add(p)
                pi = sctid_to_idx.get(p)
                if pi is not None:
                    next_frontier.extend(parent_lists[pi])
            frontier = next_frontier
        ancestor_sets.append(visited)
    return ancestor_sets


def build_sibling_sets(concepts: list[dict], ancestor_sets: list[set[str]]) -> list[set[str]]:
    """
    Siblings = concepts that share at least one 2-hop ancestor with the target.
    We approximate by: for each concept, collect its 1-hop parents' children.
    Since the full child map is expensive, we use the ancestor overlap:
    concept j is a sibling of i if ancestor_sets[i] ∩ ancestor_sets[j] ≠ ∅.
    We only compute this lazily during precursor analysis (not stored).
    """
    return ancestor_sets  # placeholder — sibling check done inline


def fold_of(concept_idx: int, n: int, n_folds: int) -> int:
    fold_size = n // n_folds
    for j in range(n_folds):
        start = j * fold_size
        end = (j + 1) * fold_size if j < n_folds - 1 else n
        if start <= concept_idx < end:
            return j
    return n_folds - 1


def main(args: argparse.Namespace) -> None:
    proj_dir = Path(args.projections_dir)
    emb_dir  = Path(args.embeddings_dir)
    ext_dir  = Path(args.extractions_dir)
    out_dir  = Path(args.output_dir)
    k        = args.k
    cv_mode  = args.cv_mode

    traces_out   = out_dir / "traces"
    analysis_out = out_dir / "trace_analysis"
    traces_out.mkdir(parents=True, exist_ok=True)
    analysis_out.mkdir(parents=True, exist_ok=True)

    log("INFO", "config", f"mode={'cv' if cv_mode else 'full'}, k={k}")

    # ── Load SNOMED data ─────────────────────────────────────────────────────
    log("INFO", "load", "Loading concepts and embeddings")
    concepts = json.loads((LOCAL_ROOT / "snomed_5k_strings.json").read_text())
    D_n = load_normalize(emb_dir / "embeddings_clinical.npy")   # (5000, 3072)
    n   = len(D_n)
    sctid_to_idx = {c.get("sctid", ""): i for i, c in enumerate(concepts)}

    # Build 2-hop ancestor sets for precursor analysis
    log("INFO", "ancestry", "Building IS-A ancestor sets (2-hop)")
    ancestor_sets = build_ancestor_sets(concepts, hops=2)

    # Precompute Gram
    log("INFO", "gram", "Precomputing Gram matrix")
    gram = (D_n @ D_n.T).astype(np.float32)

    # ── Load all layer extractions ──────────────────────────────────────────
    log("INFO", "load", "Loading per-layer extractions")
    H_layers: dict[int, np.ndarray] = {}
    for layer in LAYERS:
        ext_path = ext_dir / f"layer_{layer}.npy"
        if not ext_path.exists():
            log("WARN", "skip", f"Missing layer {layer}")
            continue
        H_layers[layer] = load_normalize(ext_path)   # (5000, 3584)
    available_layers = sorted(H_layers.keys())
    log("INFO", "load", f"Available layers: {available_layers}")

    # ── Load W matrices ──────────────────────────────────────────────────────
    if cv_mode:
        # Per-fold W for layer 26 (used for all layers in cv_mode via fold assignment)
        # For multi-layer CV: use W_fold_{j} (fitted on layer-26 training data).
        # This is the correct held-out evaluation matching sparse_decompose.py.
        W_folds: dict[int, np.ndarray] = {}
        for j in range(N_FOLDS):
            w_path = proj_dir / f"W_fold_{j}.npy"
            if not w_path.exists():
                log("ERROR", "load", f"Missing W_fold_{j}.npy — run fit_projection.py first")
                raise FileNotFoundError(w_path)
            W_folds[j] = np.load(w_path).astype(np.float32)  # (3584, 3072)
        log("INFO", "load", f"Loaded {N_FOLDS} fold W matrices")
    else:
        W_layers: dict[int, np.ndarray] = {}
        for layer in available_layers:
            w_path = proj_dir / f"W_layer_{layer}.npy"
            if not w_path.exists():
                log("WARN", "skip", f"Missing W_layer_{layer}.npy")
                continue
            W_layers[layer] = np.load(w_path).astype(np.float32)
        log("INFO", "load", f"Loaded full W matrices for layers: {list(W_layers.keys())}")

    # ── Compute OMP activations ───────────────────────────────────────────────
    # layer_coef[layer] = (n, n) sparse coef matrix, each row = concept
    layer_coef: dict[int, np.ndarray] = {}

    if cv_mode:
        # For each fold, project held-out concepts through fold-specific W,
        # run OMP, assemble into full (n, n) matrices per layer.
        fold_size = n // N_FOLDS
        fold_ranges = [(j * fold_size, (j + 1) * fold_size if j < N_FOLDS - 1 else n)
                       for j in range(N_FOLDS)]

        # Pre-allocate per-layer coef arrays
        for layer in available_layers:
            layer_coef[layer] = np.zeros((n, n), dtype=np.float32)

        for j in range(N_FOLDS):
            test_start, test_end = fold_ranges[j]
            test_idx = np.arange(test_start, test_end)
            W_j = W_folds[j]   # (3584, 3072)
            log("INFO", "omp_cv", f"Fold {j}: projecting concepts {test_start}–{test_end-1}")

            for layer in available_layers:
                H_test = H_layers[layer][test_idx]   # (n_test, 3584)
                V_test = H_test @ W_j                 # (n_test, 3072)
                V_test = V_test / (np.linalg.norm(V_test, axis=1, keepdims=True) + 1e-8)

                Xy = (D_n @ V_test.T).astype(np.float32)   # (n, n_test)
                coef = omp_batch_gram(gram, Xy, k)           # (n, n_test)

                layer_coef[layer][test_start:test_end, :] = coef.T
            log("INFO", "omp_cv", f"Fold {j} done")
    else:
        for layer in available_layers:
            log("INFO", "omp", f"Running OMP at layer {layer}, k={k}")
            W = W_layers[layer]
            V = H_layers[layer] @ W                # (n, 3072)
            V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
            Xy = (D_n @ V.T).astype(np.float32)   # (n, n)
            coef = omp_batch_gram(gram, Xy, k)
            layer_coef[layer] = coef.T             # (n_concepts, n_atoms)
            log("INFO", "omp", f"Layer {layer} done",
                nnz=int((np.abs(coef) > 1e-10).sum()))

    # ── Build traces ─────────────────────────────────────────────────────────
    log("INFO", "traces", "Building per-concept traces")
    traces: list[dict] = []
    emergence_layer: list[int | None] = []
    layer_24_dip_count = 0

    precursor_in_ancestor: list[float] = []
    precursor_in_relations: list[float] = []

    for i, c in enumerate(concepts):
        target_sctid = c.get("sctid", "")
        target_term  = c.get("preferred_term", "")
        target_idx   = i

        layer_data: dict[str, list[dict]] = {}
        target_weight_by_layer: dict[int, float] = {}

        for layer in available_layers:
            coef_row = layer_coef[layer][i]
            order    = np.argsort(np.abs(coef_row))[::-1]
            active   = order[:k]
            weights  = coef_row[active]
            mask     = np.abs(weights) > 1e-10
            active   = active[mask]
            weights  = weights[mask]

            entries = [
                {"sctid":  concepts[ai].get("sctid", ""),
                 "term":   concepts[ai].get("preferred_term", ""),
                 "weight": round(float(coef_row[ai]), 6)}
                for ai in active.tolist()
            ]
            layer_data[str(layer)] = entries
            target_weight_by_layer[layer] = float(coef_row[target_idx])

        # Emergence: first layer where target weight > threshold
        em_layer = None
        for layer in available_layers:
            if target_weight_by_layer.get(layer, 0.0) > EMERGE_THRESHOLD:
                em_layer = layer
                break
        emergence_layer.append(em_layer)

        # Layer-24 dip
        if 22 in available_layers and 24 in available_layers and 26 in available_layers:
            at_22 = target_weight_by_layer.get(22, 0.0) > EMERGE_THRESHOLD
            at_24 = target_weight_by_layer.get(24, 0.0) > EMERGE_THRESHOLD
            at_26 = target_weight_by_layer.get(26, 0.0) > EMERGE_THRESHOLD
            if at_22 and not at_24 and at_26:
                layer_24_dip_count += 1

        # Precursor analysis: concepts active at layers 20/22 (before target crystallizes)
        # 2-hop ancestor set for concept i
        precursor_sctids: set[str] = set()
        for layer in [20, 22]:
            if str(layer) not in layer_data:
                continue
            for entry in layer_data[str(layer)]:
                if entry["sctid"] != target_sctid:
                    precursor_sctids.add(entry["sctid"])

        if precursor_sctids and target_sctid:
            anc = ancestor_sets[i]   # 2-hop IS-A ancestors

            # Direct relation values
            r = concepts[i].get("relations", {}) or {}
            all_rel_vals: set[str] = set()
            for rv in r.values():
                if isinstance(rv, list):
                    for x in rv:
                        all_rel_vals.update(str(x).split("|"))
                elif isinstance(rv, str):
                    all_rel_vals.update(rv.split("|"))

            # 2-hop ancestor match: precursor in the 2-hop ancestor set of target
            in_anc = sum(1 for s in precursor_sctids if s in anc)
            in_rel = sum(1 for s in precursor_sctids if s in all_rel_vals)

            # Sibling match: target's ancestors overlap with precursor's ancestors
            # (i.e., share a common grandparent — clinically related concepts)
            target_anc = ancestor_sets[i]
            in_sibling = sum(
                1 for s in precursor_sctids
                if s in sctid_to_idx and (ancestor_sets[sctid_to_idx[s]] & target_anc)
            )

            n_pre = len(precursor_sctids)
            precursor_in_ancestor.append(in_anc / n_pre)
            precursor_in_relations.append(in_rel / n_pre)

        traces.append({
            "sctid":         target_sctid,
            "preferred_term": target_term,
            "semantic_tag":  c.get("semantic_tag", ""),
            "target_weights_by_layer": {str(l): round(target_weight_by_layer.get(l, 0.0), 6)
                                         for l in available_layers},
            "emergence_layer": em_layer,
            "layers": layer_data,
        })

    log("INFO", "traces", "Traces built", n=len(traces))

    # ── Aggregate analysis ───────────────────────────────────────────────────
    emergence_dist: dict[str, int] = {}
    for em in emergence_layer:
        key = f"layer_{em}" if em is not None else "never"
        emergence_dist[key] = emergence_dist.get(key, 0) + 1

    n_emerged = sum(1 for em in emergence_layer if em is not None)
    mean_pre_anc = float(np.mean(precursor_in_ancestor)) if precursor_in_ancestor else 0.0
    mean_pre_rel = float(np.mean(precursor_in_relations)) if precursor_in_relations else 0.0

    log("RESULT", "traces", "Emergence distribution",
        **{k_str: v for k_str, v in emergence_dist.items()},
        n_ever_emerged=n_emerged,
        layer_24_dip_count=layer_24_dip_count)
    log("RESULT", "traces", "Precursor analysis",
        mean_precursor_in_ancestors=round(mean_pre_anc, 4),
        mean_precursor_in_relations=round(mean_pre_rel, 4))

    # ── Save outputs ─────────────────────────────────────────────────────────
    traces_path = traces_out / "traces.json"
    traces_path.write_text(json.dumps(traces, indent=2))
    log("INFO", "save", "Saved traces.json", n=len(traces))

    (analysis_out / "emergence_distribution.json").write_text(
        json.dumps(emergence_dist, indent=2))

    (analysis_out / "layer_24_dip_count.json").write_text(json.dumps({
        "layer_24_dip_count": layer_24_dip_count,
        "description": "Concepts active at layer 22, absent at 24, reappear at 26",
        "fraction": round(layer_24_dip_count / n, 4),
    }, indent=2))

    (analysis_out / "precursor_analysis.json").write_text(json.dumps({
        "mean_precursor_in_ancestor_set_2hop": round(mean_pre_anc, 6),
        "mean_precursor_in_direct_relations": round(mean_pre_rel, 6),
        "n_concepts_with_precursors": len(precursor_in_ancestor),
        "ancestor_hops": 2,
        "description": (
            "Fraction of early-layer (20+22) active concepts that are within 2-hop IS-A "
            "ancestors or direct relation values of the target concept."
        ),
    }, indent=2))

    summary = {
        "mode": "cv" if cv_mode else "full",
        "n_concepts": n,
        "k": k,
        "available_layers": available_layers,
        "emergence_distribution": emergence_dist,
        "n_ever_emerged": n_emerged,
        "emergence_rate": round(n_emerged / n, 4),
        "layer_24_dip_count": layer_24_dip_count,
        "layer_24_dip_fraction": round(layer_24_dip_count / n, 4),
        "mean_precursor_in_ancestor_set_2hop": round(mean_pre_anc, 6),
        "mean_precursor_in_direct_relations": round(mean_pre_rel, 6),
    }
    (analysis_out / "trace_summary.json").write_text(json.dumps(summary, indent=2))
    log("RESULT", "traces", "Trace summary saved", **summary)

    print(f"\nTraces → {traces_path}")
    print(f"\nEmergence distribution:")
    for k_str, v in sorted(emergence_dist.items()):
        print(f"  {k_str:20s}: {v:5d}  ({100*v/n:.1f}%)")
    print(f"\n  Layer-24 dip pattern: {layer_24_dip_count} concepts ({100*layer_24_dip_count/n:.1f}%)")
    print(f"  Precursor in 2-hop ancestors (mean): {mean_pre_anc:.4f}")
    print(f"  Precursor in direct relations (mean): {mean_pre_rel:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--projections-dir",  default=str(LOCAL_ROOT / "models"))
    parser.add_argument("--embeddings-dir",   default=str(LOCAL_ROOT / "embeddings_5k"))
    parser.add_argument("--extractions-dir",  default=str(LOCAL_ROOT / "extractions_5k_iso"))
    parser.add_argument("--output-dir",       default=str(LOCAL_ROOT / "results"))
    parser.add_argument("--k",                type=int, default=10)
    parser.add_argument("--cv-mode",          action="store_true",
                        help="Use fold-specific W matrices for out-of-sample evaluation")
    main(parser.parse_args())
