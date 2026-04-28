"""
Fit linear projection W: residual_stream(3584) → SNOMED_embedding_space(3072).

W = lstsq(H_n, D_n) — normalized isolation extractions → normalized SNOMED embeddings.

Outputs:
  models/W_full.npy          — layer 26, fitted on all 5000 concepts
  models/W_layer_{l}.npy     — per-layer W fitted on all 5000 (layers 20–30)
  models/W_fold_{j}.npy      — layer-26 fold-specific W for CV evaluation (j=0..4)
  models/projection_meta.json

Usage:
    python fit_projection.py [--extractions-dir ...] [--embeddings-dir ...] [--output-dir ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LOCAL_ROOT = Path(__file__).parent
LAYERS = [20, 22, 24, 26, 28, 30]
N_FOLDS = 5


def log(level: str, step: str, msg: str, **kw) -> None:
    import datetime
    rec = {"ts": datetime.datetime.utcnow().isoformat() + "Z",
           "level": level, "module": "projection", "step": step, "msg": msg}
    rec.update(kw)
    print(json.dumps(rec), file=sys.stderr, flush=True)


def load_and_normalize(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / (norms + 1e-8)


def fit_lstsq(H_n: np.ndarray, D_n: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Returns (W, mean_residual_sq, condition_number)."""
    W, residuals, rank, sv = np.linalg.lstsq(H_n, D_n, rcond=None)
    # Compute mean normalized reconstruction error
    recon = H_n @ W
    recon_n = recon / (np.linalg.norm(recon, axis=1, keepdims=True) + 1e-8)
    cos_sim = (recon_n * D_n).sum(axis=1)
    mean_cos = float(cos_sim.mean())
    cond = float(sv[0] / (sv[-1] + 1e-12)) if len(sv) > 0 else 0.0
    return W.astype(np.float32), mean_cos, cond


def main(args: argparse.Namespace) -> None:
    ext_dir = Path(args.extractions_dir)
    emb_dir = Path(args.embeddings_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load SNOMED embeddings (clinical format)
    log("INFO", "load", "Loading clinical SNOMED embeddings")
    D_n = load_and_normalize(emb_dir / "embeddings_clinical.npy")
    n = len(D_n)
    log("INFO", "load", f"Loaded embeddings", shape=list(D_n.shape))

    meta: dict = {"layers": {}, "cv_folds": {}}

    # ── Per-layer W matrices (full dataset) ─────────────────────────────────
    for layer in LAYERS:
        layer_path = ext_dir / f"layer_{layer}.npy"
        if not layer_path.exists():
            log("WARN", "skip", f"Missing layer {layer}, skipping", path=str(layer_path))
            continue
        log("INFO", "fit", f"Fitting W for layer {layer}")
        H_n = load_and_normalize(layer_path)
        W, mean_cos, cond = fit_lstsq(H_n, D_n)
        out_path = out_dir / f"W_layer_{layer}.npy"
        np.save(out_path, W)
        meta["layers"][str(layer)] = {
            "mean_cos_sim": round(mean_cos, 6),
            "condition_number": round(cond, 2),
            "shape": list(W.shape),
        }
        log("RESULT", "fit", f"Layer {layer} W fitted",
            mean_cos_sim=round(mean_cos, 6), condition_number=round(cond, 2))

    # W_full = layer 26 full fit (same as W_layer_26, explicit alias)
    import shutil
    shutil.copy(out_dir / "W_layer_26.npy", out_dir / "W_full.npy")
    log("INFO", "save", "Saved W_full.npy (copy of W_layer_26.npy)")

    # ── 5-fold CV W matrices for layer 26 ───────────────────────────────────
    log("INFO", "cv", "Fitting 5-fold CV W matrices for layer 26")
    H26_n = load_and_normalize(ext_dir / "layer_26.npy")
    fold_size = n // N_FOLDS
    fold_cos_sims = []

    for j in range(N_FOLDS):
        test_start = j * fold_size
        test_end   = (j + 1) * fold_size if j < N_FOLDS - 1 else n
        mask = np.ones(n, dtype=bool)
        mask[test_start:test_end] = False
        H_train = H26_n[mask]
        D_train  = D_n[mask]
        H_test   = H26_n[~mask]
        D_test   = D_n[~mask]

        W_j, _, _ = fit_lstsq(H_train, D_train)

        # Eval on held-out
        recon_test = H_test @ W_j
        recon_test_n = recon_test / (np.linalg.norm(recon_test, axis=1, keepdims=True) + 1e-8)
        fold_cos = float((recon_test_n * D_test).sum(axis=1).mean())
        fold_cos_sims.append(round(fold_cos, 6))

        out_path = out_dir / f"W_fold_{j}.npy"
        np.save(out_path, W_j)
        log("RESULT", "cv", f"Fold {j} fitted",
            test_range=[test_start, test_end], held_out_mean_cos=round(fold_cos, 6))
        meta["cv_folds"][str(j)] = {
            "test_range": [test_start, test_end],
            "held_out_mean_cos_sim": round(fold_cos, 6),
        }

    meta["cv_mean_cos_sim"] = round(float(np.mean(fold_cos_sims)), 6)
    log("RESULT", "cv", "5-fold CV complete",
        mean_cos_sim=meta["cv_mean_cos_sim"], per_fold=fold_cos_sims)

    # Save meta
    (out_dir / "projection_meta.json").write_text(json.dumps(meta, indent=2))
    log("INFO", "save", "Saved projection_meta.json", path=str(out_dir / "projection_meta.json"))
    print(f"\nSaved projections → {out_dir}")
    print(f"  W_full.npy (layer 26, all data)")
    for layer in LAYERS:
        if (out_dir / f"W_layer_{layer}.npy").exists():
            m = meta["layers"].get(str(layer), {})
            print(f"  W_layer_{layer}.npy  cos_sim={m.get('mean_cos_sim','?')}  cond={m.get('condition_number','?')}")
    print(f"  W_fold_{{0..4}}.npy  (CV mean cos_sim={meta['cv_mean_cos_sim']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extractions-dir", default=str(LOCAL_ROOT / "extractions_5k_iso"))
    parser.add_argument("--embeddings-dir",  default=str(LOCAL_ROOT / "embeddings_5k"))
    parser.add_argument("--output-dir",      default=str(LOCAL_ROOT / "models"))
    main(parser.parse_args())
