"""
Task 4: Train the Sparse Cross-Modal Autoencoder (SCM-AE).

Architecture:
  Encoder: Linear(hidden_dim, num_concepts) + ReLU  [trained]
  Decoder: Frozen SNOMED embedding matrix (num_concepts, embed_dim)
  Projection: Linear(hidden_dim, embed_dim) [trained, only if dims differ]

  Loss = MSE(proj(h), activations @ D) + lambda * L1(activations)

Trains 12 configs (6 layers x 2 embedding formats), sweeps lambda, picks best.

Usage:
  python train_scmae.py --embeddings-dir embeddings/ --extractions-dir extractions/ --output-dir results/
  python train_scmae.py ... --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

import utils.logging as log
import utils.metrics as M

MODULE = "train"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config() -> dict:
    with open(Path(__file__).parent / "config.yaml") as f:
        return yaml.safe_load(f)


@dataclass
class TrainConfig:
    layer: int
    fmt: str  # "structured" | "clinical"
    lam: float
    epochs: int
    batch_size: int
    lr: float
    l0_threshold: int
    hidden_dim: int
    embed_dim: int
    num_concepts: int


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SCMAE(nn.Module):
    def __init__(self, hidden_dim: int, num_concepts: int, embed_dim: int, decoder_matrix: torch.Tensor):
        super().__init__()
        self.needs_proj = hidden_dim != embed_dim
        self.encoder = nn.Linear(hidden_dim, num_concepts)
        self.relu = nn.ReLU()
        if self.needs_proj:
            self.proj = nn.Linear(hidden_dim, embed_dim)
        # Frozen decoder: (num_concepts, embed_dim)
        self.register_buffer("D", decoder_matrix)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        activations = self.relu(self.encoder(h))          # (B, num_concepts)
        h_recon = activations @ self.D                    # (B, embed_dim)
        h_target = self.proj(h) if self.needs_proj else h # (B, embed_dim)
        return activations, h_target, h_recon


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one(
    cfg: TrainConfig,
    h: np.ndarray,
    D: np.ndarray,
    labels: np.ndarray,
    parent_map: dict[int, list[int]],
    device: torch.device,
) -> dict:
    # L2-normalize residual stream rows to unit norm so scale matches Gemini embeddings
    h_norm = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-8)
    h_t = torch.tensor(h_norm, dtype=torch.float32, device=device)
    # L2-normalize decoder rows too (Gemini embeddings should be ~unit but enforce it)
    D_norm = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
    D_t = torch.tensor(D_norm, dtype=torch.float32, device=device)

    model = SCMAE(cfg.hidden_dim, cfg.num_concepts, cfg.embed_dim, D_t).to(device)
    # Freeze decoder
    model.D.requires_grad_(False)

    params = [p for name, p in model.named_parameters() if name != "D"]
    optimizer = torch.optim.Adam(params, lr=cfg.lr)

    n = len(h_t)
    t0 = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        steps = 0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i: i + cfg.batch_size]
            batch_h = h_t[idx]
            activations, h_target, h_recon = model(batch_h)
            # Cosine loss: scale-invariant, bounded [0,2], no NaN from scale mismatch
            h_target_n = nn.functional.normalize(h_target, dim=-1)
            h_recon_n = nn.functional.normalize(h_recon, dim=-1)
            cos_loss = (1 - (h_target_n * h_recon_n).sum(dim=-1)).mean()
            l1 = activations.abs().mean()
            loss = cos_loss + cfg.lam * l1
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            steps += 1

        if (epoch + 1) % 100 == 0:
            log.progress(
                MODULE, "epoch",
                f"layer_{cfg.layer}_{cfg.fmt} lam={cfg.lam} epoch {epoch+1}/{cfg.epochs}",
                layer=cfg.layer, fmt=cfg.fmt, lam=cfg.lam,
                epoch=epoch + 1, loss=round(epoch_loss / steps, 6),
                elapsed_s=round(time.time() - t0, 1),
            )

    # Evaluate
    model.eval()
    with torch.no_grad():
        activations_all, h_target_all, h_recon_all = model(h_t)

    acts_np = activations_all.cpu().numpy()
    h_target_np = h_target_all.cpu().numpy()
    h_recon_np = h_recon_all.cpu().numpy()

    h_target_n = h_target_np / (np.linalg.norm(h_target_np, axis=1, keepdims=True) + 1e-8)
    h_recon_n = h_recon_np / (np.linalg.norm(h_recon_np, axis=1, keepdims=True) + 1e-8)
    recon_mse = float(np.mean((h_target_n - h_recon_n) ** 2))
    ml0 = M.mean_l0(acts_np)
    medl0 = M.median_l0(acts_np)

    if ml0 > cfg.l0_threshold:
        log.warn(MODULE, "metrics", f"mean_l0={ml0:.1f} exceeds threshold {cfg.l0_threshold}",
                 layer=cfg.layer, fmt=cfg.fmt, lam=cfg.lam)

    return {
        "top1_acc": M.top_k_accuracy(acts_np, labels, 1),
        "top5_acc": M.top_k_accuracy(acts_np, labels, 5),
        "top10_acc": M.top_k_accuracy(acts_np, labels, 10),
        "recon_mse": recon_mse,
        "mean_l0": ml0,
        "median_l0": medl0,
        "parent_hit": M.parent_hit_rate(acts_np, labels, parent_map, k=5),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings-dir", required=True, type=Path)
    parser.add_argument("--extractions-dir", required=True, type=Path)
    parser.add_argument("--strings-json", default="snomed_1k_strings.json", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    t_cfg = cfg["training"]
    layers: list[int] = cfg["model"]["layers"]
    hidden_dim: int = cfg["model"]["hidden_dim"]
    embed_dim: int = cfg["embedding"]["dim"]
    lambda_values: list[float] = t_cfg["lambda_values"]

    log.info(MODULE, "init", "SCM-AE training started",
             layers=layers, lambda_values=lambda_values,
             epochs=t_cfg["epochs"], batch_size=t_cfg["batch_size"])

    # Validate inputs
    for layer in layers:
        for fmt in ("structured", "clinical"):
            ext_path = args.extractions_dir / f"layer_{layer}.npy"
            emb_path = args.embeddings_dir / f"embeddings_{fmt}.npy"
            if not ext_path.exists():
                log.error(MODULE, "validate", f"Missing extraction: {ext_path}", suggestion="Run modal_extract.py first")
                sys.exit(1)
            if not emb_path.exists():
                log.error(MODULE, "validate", f"Missing embeddings: {emb_path}", suggestion="Run generate_embeddings.py first")
                sys.exit(1)

    if args.dry_run:
        log.info(MODULE, "dry_run", "Dry run — all inputs validated, no training run")
        print(f"[DRY RUN] Would train {len(layers) * 2} configs x {len(lambda_values)} lambdas = {len(layers) * 2 * len(lambda_values)} runs")
        return

    # Load concept index and build parent map
    idx_path = args.embeddings_dir / "concept_index.json"
    concept_index: dict[str, str] = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    sctid_to_row = {v: int(k) for k, v in concept_index.items()}

    strings: list[dict] = []
    if args.strings_json.exists():
        strings = json.loads(args.strings_json.read_text(encoding="utf-8"))

    parent_map: dict[int, list[int]] = {}
    for record in strings:
        row = sctid_to_row.get(record["sctid"])
        if row is None:
            continue
        parents = record.get("parents", [])
        parent_rows = [sctid_to_row[p] for p in parents if p in sctid_to_row]
        if parent_rows:
            parent_map[row] = parent_rows

    labels = np.arange(len(concept_index), dtype=np.int64)
    num_concepts = len(concept_index) or 1000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(MODULE, "init", f"Using device: {device}", num_concepts=num_concepts)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    best: Optional[dict] = None

    for layer in layers:
        h = np.load(args.extractions_dir / f"layer_{layer}.npy")  # (1000, hidden_dim)

        for fmt in ("structured", "clinical"):
            D = np.load(args.embeddings_dir / f"embeddings_{fmt}.npy")  # (1000, embed_dim)
            config_key = f"layer_{layer}_{fmt}"
            log.info(MODULE, "config_start", f"Starting config: {config_key}",
                     layer=layer, fmt=fmt, h_shape=list(h.shape), D_shape=list(D.shape))

            best_lam_result: Optional[dict] = None

            for lam in lambda_values:
                tcfg = TrainConfig(
                    layer=layer, fmt=fmt, lam=lam,
                    epochs=t_cfg["epochs"], batch_size=t_cfg["batch_size"], lr=t_cfg["learning_rate"],
                    l0_threshold=t_cfg["l0_threshold"],
                    hidden_dim=h.shape[1], embed_dim=D.shape[1], num_concepts=D.shape[0],
                )
                metrics = train_one(tcfg, h, D, labels, parent_map, device)

                entry = {"layer": layer, "fmt": fmt, "lam": lam, **metrics}
                log.result(
                    MODULE, "lambda_result",
                    f"{config_key} lam={lam}",
                    layer=layer, fmt=fmt, lam=lam,
                    top1_acc=round(metrics["top1_acc"], 4),
                    top5_acc=round(metrics["top5_acc"], 4),
                    top10_acc=round(metrics["top10_acc"], 4),
                    recon_mse=round(metrics["recon_mse"], 6),
                    mean_l0=round(metrics["mean_l0"], 2),
                    parent_hit=round(metrics["parent_hit"], 4),
                )

                # Pick best lambda: highest top5 while l0 < threshold
                if metrics["mean_l0"] < t_cfg["l0_threshold"]:
                    if best_lam_result is None or metrics["top5_acc"] > best_lam_result["top5_acc"]:
                        best_lam_result = entry

            chosen = best_lam_result or entry  # fallback if all exceed l0 threshold
            all_results.append(chosen)

            if best is None or chosen["top5_acc"] > best["top5_acc"]:
                best = chosen

    # Decision
    best_top5 = best["top5_acc"] if best else 0.0
    proceed_thresh = t_cfg["top5_proceed_threshold"]
    nonlinear_thresh = t_cfg["top5_nonlinear_threshold"]

    if best_top5 >= proceed_thresh:
        recommendation = "PROCEED_TO_PHASE_2"
        reasoning = (
            f"Top-5 accuracy of {best_top5:.0%} on layer {best['layer']} {best['fmt']} format "
            f"exceeds {proceed_thresh:.0%} threshold. Linear alignment is viable."
        )
    elif best_top5 >= nonlinear_thresh:
        recommendation = "NEEDS_NONLINEAR_ENCODER"
        reasoning = (
            f"Best top-5 accuracy {best_top5:.0%} is below {proceed_thresh:.0%} but above "
            f"{nonlinear_thresh:.0%}. Linear encoder insufficient — try MLP or attention-based encoder."
        )
    else:
        recommendation = "ALIGNMENT_INSUFFICIENT"
        reasoning = (
            f"Best top-5 accuracy {best_top5:.0%} is below {nonlinear_thresh:.0%}. "
            f"Cross-modal alignment signal not detected at this scale. Consider different layers, "
            f"prompt design, or embedding model."
        )

    summary = {
        "best_config": {
            "layer": best["layer"],
            "format": best["fmt"],
            "lambda": best["lam"],
            "top5_accuracy": round(best["top5_acc"], 4),
            "reconstruction_mse": round(best["recon_mse"], 6),
            "mean_l0": round(best["mean_l0"], 2),
        },
        "all_configs": all_results,
        "recommendation": recommendation,
        "reasoning": reasoning,
    }

    out_path = args.output_dir / "results_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(MODULE, "save_results", f"Saved {out_path}", path=str(out_path))

    # Human-readable summary table
    print("\n" + "=" * 70)
    print("SCM-AE RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Config':<30} {'λ':>6} {'top1':>6} {'top5':>6} {'top10':>7} {'L0':>6}")
    print("-" * 70)
    for r in all_results:
        key = f"layer_{r['layer']}_{r['fmt']}"
        print(f"{key:<30} {r['lam']:>6.3f} {r['top1_acc']:>6.3f} {r['top5_acc']:>6.3f} {r['top10_acc']:>7.3f} {r['mean_l0']:>6.1f}")
    print("=" * 70)
    print(f"\nRecommendation: {recommendation}")
    print(f"Reasoning:      {reasoning}\n")


if __name__ == "__main__":
    main()
