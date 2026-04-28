"""
Sparse decomposition of projected residual stream vectors in SNOMED embedding space.

Given projected vector v (already in SNOMED space via W), find k SNOMED concepts
whose embeddings best reconstruct v via Orthogonal Matching Pursuit (OMP).

Sweeps k = 3, 5, 10, 15, 20. Uses 5-fold CV (W_fold_j matrices) for accuracy.
Compares OMP to cosine top-k baseline.

Outputs:
  results/sparse_decomp/
    decomposition_k{k}.json     — per-concept active concepts and weights
    accuracy_by_k.json          — top-1/5 accuracy per k (OMP vs cosine baseline)
    coherence_by_k.json         — mean pairwise Jaccard of active concepts per k

Usage:
    python sparse_decompose.py [--projections-dir ...] [--embeddings-dir ...] ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LOCAL_ROOT = Path(__file__).parent
N_FOLDS    = 5
K_VALUES   = [3, 5, 10, 15, 20]


def log(level: str, step: str, msg: str, **kw) -> None:
    import datetime
    rec = {"ts": datetime.datetime.utcnow().isoformat() + "Z",
           "level": level, "module": "sparse_decomp", "step": step, "msg": msg}
    rec.update(kw)
    print(json.dumps(rec), file=sys.stderr, flush=True)


def load_normalize(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)


def omp_batch(gram: np.ndarray, Xy: np.ndarray, k: int) -> np.ndarray:
    """
    OMP for multiple signals using precomputed Gram and X.T @ Y.
    gram : (n_atoms, n_atoms) = D_n @ D_n.T
    Xy   : (n_atoms, n_signals) = D_n @ V.T  (cosine sims of each signal to each atom)
    Returns coef: (n_atoms, n_signals)
    """
    from sklearn.linear_model import orthogonal_mp_gram
    # orthogonal_mp_gram expects Gram: (n_atoms, n_atoms), Xy: (n_atoms,) or (n_atoms, n_targets)
    coef = orthogonal_mp_gram(gram, Xy, n_nonzero_coefs=k, copy_Gram=False, copy_Xy=False)
    return coef  # (n_atoms, n_signals)


def build_relation_sets(snomed_path: Path) -> list[set]:
    REL_KEYS = ["finding_site", "assoc_morphology", "causative_agent", "parents"]
    concepts = json.loads(snomed_path.read_text())
    rel_sets = []
    for c in concepts:
        r = c.get("relations", {}) or {}
        vals: set[str] = set()
        for key in REL_KEYS:
            v = r.get(key)
            if not v:
                continue
            if isinstance(v, list):
                for item in v:
                    if item:
                        vals.update(x.strip() for x in str(item).split("|") if x.strip())
            elif isinstance(v, str):
                vals.update(x.strip() for x in v.split("|") if x.strip())
        rel_sets.append(vals)
    return rel_sets


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return len(a & b) / u if u > 0 else 0.0


def main(args: argparse.Namespace) -> None:
    proj_dir = Path(args.projections_dir)
    emb_dir  = Path(args.embeddings_dir)
    ext_dir  = Path(args.extractions_dir)
    out_dir  = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────────
    log("INFO", "load", "Loading embeddings and extractions (layer 26)")
    D_n  = load_normalize(emb_dir / "embeddings_clinical.npy")   # (5000, 3072)
    H26  = load_normalize(ext_dir / "layer_26.npy")              # (5000, 3584)
    n    = len(D_n)

    concepts = json.loads((LOCAL_ROOT / "snomed_5k_strings.json").read_text())
    rel_sets = build_relation_sets(LOCAL_ROOT / "snomed_5k_strings.json")
    log("INFO", "load", f"Loaded {n} concepts, relation sets built")

    # Precompute Gram matrix (used by OMP for all concepts and k values)
    log("INFO", "gram", "Precomputing Gram matrix D_n @ D_n.T")
    gram = (D_n @ D_n.T).astype(np.float32)   # (5000, 5000)
    log("INFO", "gram", "Gram matrix ready", shape=list(gram.shape))

    # Fold boundaries (same as fit_projection.py and stratified_accuracy.py)
    fold_size = n // N_FOLDS
    fold_ranges = [(j * fold_size, (j + 1) * fold_size if j < N_FOLDS - 1 else n)
                   for j in range(N_FOLDS)]

    # ── Accumulate per-concept results across all k values ───────────────────
    # For each concept store: {k: {"active_idx": [...], "weights": [...]}}
    per_concept: list[dict] = [{"sctid": c.get("sctid", ""),
                                 "preferred_term": c.get("preferred_term", ""),
                                 "k_results": {}}
                                for c in concepts]

    accuracy_by_k: dict[int, dict] = {}
    coherence_by_k: dict[int, dict] = {}

    for k in K_VALUES:
        log("INFO", "omp", f"Running OMP with k={k}")

        omp_top1_hits = 0
        omp_top5_hits = 0
        cos_top1_hits = 0
        cos_top5_hits = 0
        recon_errors  = []
        coherence_scores = []

        for j in range(N_FOLDS):
            test_start, test_end = fold_ranges[j]
            test_idx = np.arange(test_start, test_end)
            W_j = np.load(proj_dir / f"W_fold_{j}.npy").astype(np.float32)  # (3584, 3072)

            H_test = H26[test_idx]             # (n_test, 3584)
            V_test = H_test @ W_j              # (n_test, 3072)
            V_test = V_test / (np.linalg.norm(V_test, axis=1, keepdims=True) + 1e-8)

            # Cosine sims for OMP: D_n @ V_test.T → (5000, n_test)
            Xy = (D_n @ V_test.T).astype(np.float32)

            # OMP batch: coef (5000, n_test)
            coef = omp_batch(gram, Xy, k)

            # Cosine baseline: top-k by D_n @ v similarity = Xy columns
            for local_i, global_i in enumerate(test_idx):
                c_vec = coef[:, local_i]        # (5000,) sparse weights
                s_vec = Xy[:, local_i]          # (5000,) cosine similarities

                # Active concepts by OMP weight magnitude
                omp_order = np.argsort(np.abs(c_vec))[::-1]
                active_k  = omp_order[:k].tolist()
                active_nz = omp_order[np.abs(c_vec[omp_order]) > 1e-10].tolist()

                # Accuracy
                omp_top1_hits += int(global_i == active_k[0])
                omp_top5_hits += int(global_i in active_k[:5])
                cos_order = np.argsort(s_vec)[::-1]
                cos_top1_hits += int(global_i == cos_order[0])
                cos_top5_hits += int(global_i in cos_order[:5].tolist())

                # Reconstruction error: ||v - D_n.T @ coef||^2 / ||v||^2
                recon = D_n.T @ c_vec
                err   = float(np.sum((V_test[local_i] - recon) ** 2) /
                               (np.sum(V_test[local_i] ** 2) + 1e-12))
                recon_errors.append(err)

                # Coherence: mean pairwise Jaccard of active concept relation sets
                if len(active_nz) >= 2:
                    pairs = [(active_nz[a], active_nz[b])
                             for a in range(len(active_nz)) for b in range(a + 1, len(active_nz))]
                    coh = float(np.mean([jaccard(rel_sets[a], rel_sets[b]) for a, b in pairs[:20]]))
                else:
                    coh = 0.0
                coherence_scores.append(coh)

                # Store per-concept result (overwritten per fold — test concepts don't overlap)
                weights = c_vec[active_k].tolist()
                per_concept[global_i]["k_results"][str(k)] = {
                    "active_idx":  active_k,
                    "weights":     weights,
                    "recon_error": round(err, 6),
                    "coherence":   round(coh, 4),
                }

        total = n
        omp_t1 = omp_top1_hits / total
        omp_t5 = omp_top5_hits / total
        cos_t1 = cos_top1_hits / total
        cos_t5 = cos_top5_hits / total
        mean_recon = float(np.mean(recon_errors))
        mean_coh   = float(np.mean(coherence_scores))

        accuracy_by_k[k] = {
            "omp_top1": round(omp_t1, 6), "omp_top5": round(omp_t5, 6),
            "cos_top1": round(cos_t1, 6), "cos_top5": round(cos_t5, 6),
            "mean_recon_error": round(mean_recon, 6),
        }
        coherence_by_k[k] = {"mean_pairwise_jaccard": round(mean_coh, 6)}

        log("RESULT", "omp", f"k={k} done",
            omp_top1=round(omp_t1, 4), omp_top5=round(omp_t5, 4),
            cos_top1=round(cos_t1, 4), cos_top5=round(cos_t5, 4),
            mean_recon_error=round(mean_recon, 6), mean_coherence=round(mean_coh, 4))

        # Save per-k decomposition (indexed by concept idx for fast lookup)
        decomp = [{"idx": i, "sctid": per_concept[i]["sctid"],
                   "preferred_term": per_concept[i]["preferred_term"],
                   **per_concept[i]["k_results"].get(str(k), {})}
                  for i in range(n)]
        (out_dir / f"decomposition_k{k}.json").write_text(json.dumps(decomp, indent=2))
        log("INFO", "save", f"Saved decomposition_k{k}.json")

    # ── Save aggregate results ───────────────────────────────────────────────
    (out_dir / "accuracy_by_k.json").write_text(json.dumps(accuracy_by_k, indent=2))
    (out_dir / "coherence_by_k.json").write_text(json.dumps(coherence_by_k, indent=2))
    log("INFO", "save", "Saved accuracy_by_k.json and coherence_by_k.json")

    print(f"\nResults → {out_dir}")
    print(f"\n{'k':>4}  {'OMP-1':>7}  {'OMP-5':>7}  {'COS-1':>7}  {'COS-5':>7}  {'recon_err':>10}  {'coherence':>10}")
    for k in K_VALUES:
        a = accuracy_by_k[k]
        c = coherence_by_k[k]
        print(f"{k:>4}  {a['omp_top1']:>7.4f}  {a['omp_top5']:>7.4f}  "
              f"{a['cos_top1']:>7.4f}  {a['cos_top5']:>7.4f}  "
              f"{a['mean_recon_error']:>10.6f}  {c['mean_pairwise_jaccard']:>10.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--projections-dir", default=str(LOCAL_ROOT / "models"))
    parser.add_argument("--embeddings-dir",  default=str(LOCAL_ROOT / "embeddings_5k"))
    parser.add_argument("--extractions-dir", default=str(LOCAL_ROOT / "extractions_5k_iso"))
    parser.add_argument("--output-dir",      default=str(LOCAL_ROOT / "results" / "sparse_decomp"))
    main(parser.parse_args())
