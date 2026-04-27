"""
Modal wrapper for SCM-AE training — fully self-contained, no external file deps.

Usage:
  modal run modal_train.py
  modal run modal_train.py --dry-run
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "oc-lrt-train-v3"
VOLUME_NAME = "oc-lrt-vol"
LOCAL_ROOT = Path(__file__).parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.3.1", "numpy==1.26.4")
)

# For isolation mode, only layer 26 (first reliable post-dip signal) + neighbours
LAYERS_NAMED = [20, 22, 24, 26, 28, 30]
LAYERS_ISO   = [26]          # focused run; extend to [24, 26, 28] if needed

FORMATS     = ["structured", "clinical"]
LAMBDAS     = [0.01, 0.1, 1.0]      # L1 sparsity weights (pruned — all gave same result)
CONTRASTIVE_MUS = [0.0, 0.1, 1.0]  # InfoNCE weight: 0.0 = reconstruction only (baseline)
TAU         = 0.07   # InfoNCE temperature (standard SimCLR value)
EPOCHS      = 500
BATCH_SIZE  = 128
LR          = 3e-4
L0_THRESH   = 50
MLP_HIDDEN  = 4096


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=7200,
)
def run_training(isolation: bool = False, mlp: bool = False, dry_run: bool = False) -> str:
    import sys, time
    import numpy as np
    import torch
    import torch.nn as nn

    def log(level, step, msg, **kw):
        import json as _j, datetime
        rec = {"ts": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
               "level": level, "module": "train", "step": step, "msg": msg}
        rec.update(kw)
        print(_j.dumps(rec), file=sys.stderr, flush=True)

    def top_k_retrieval_acc(acts, D, labels, k):
        """Reconstruct via frozen decoder, rank against all concept embeddings by cosine sim."""
        h_recon = acts @ D                                                      # (N, embed_dim)
        h_n = h_recon / (np.linalg.norm(h_recon, axis=1, keepdims=True) + 1e-8)
        D_n = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
        sims = h_n @ D_n.T                                                      # (N, num_concepts)
        top_k_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
        return float(sum(labels[i] in top_k_idx[i] for i in range(len(labels)))) / len(labels)

    def mean_l0(acts): return float(np.mean(np.sum(acts > 0, axis=1)))

    encoder_type = "mlp" if mlp else "linear"
    mode = "isolation" if isolation else "named"
    LAYERS = LAYERS_ISO if isolation else LAYERS_NAMED

    # ── Check data ──────────────────────────────────────────────────────────
    emb_dir = Path("/vol/embeddings_5k")
    ext_dir = Path("/vol/extractions_5k_iso" if isolation else "/vol/extractions_5k")

    log("INFO", "data_check", f"Checking input files (mode={mode}, encoder={encoder_type})")
    for fmt in FORMATS:
        p = emb_dir / f"embeddings_{fmt}.npy"
        D = np.load(str(p))
        log("INFO", "data_check", f"Embeddings {fmt}", shape=list(D.shape),
            has_nan=bool(np.isnan(D).any()), norm_mean=round(float(np.linalg.norm(D, axis=1).mean()), 4))

    ext_p = ext_dir / f"layer_{LAYERS[0]}.npy"
    H = np.load(str(ext_p))
    log("INFO", "data_check", f"Residual stream layer {LAYERS[0]}", shape=list(H.shape),
        has_nan=bool(np.isnan(H).any()), norm_mean=round(float(np.linalg.norm(H, axis=1).mean()), 4),
        val_min=round(float(H.min()), 4), val_max=round(float(H.max()), 4))

    if dry_run:
        log("INFO", "dry_run", "Dry run complete — data looks OK")
        return json.dumps({"status": "dry_run"})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("INFO", "init", f"Device: {device}")

    suffix = ("_iso" if isolation else "") + ("_mlp" if mlp else "")
    out = Path("/vol/results_5k")
    out.mkdir(exist_ok=True)

    n_total = np.load(str(ext_dir / f"layer_{LAYERS[0]}.npy")).shape[0]
    labels = np.arange(n_total, dtype=np.int64)
    all_results = []
    best = None

    # Checkpoint dir — one JSON per (layer, fmt, lam, mu) config
    ckpt_dir = out / f"ckpts{suffix}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def ckpt_key(layer, fmt, lam, mu):
        return ckpt_dir / f"l{layer}_{fmt}_lam{lam}_mu{mu}.json"

    def load_checkpoints():
        loaded = []
        for f in ckpt_dir.glob("*.json"):
            try:
                loaded.append(json.loads(f.read_text()))
            except Exception:
                pass
        return loaded

    # Resume: load already-completed configs
    prior = load_checkpoints()
    if prior:
        all_results.extend(prior)
        log("INFO", "resume", f"Resuming — {len(prior)} configs already done, skipping them")

    for layer in LAYERS:
        H_raw = np.load(str(ext_dir / f"layer_{layer}.npy")).astype(np.float32)
        # Replace any NaN/Inf in residual stream
        H_raw = np.nan_to_num(H_raw, nan=0.0, posinf=0.0, neginf=0.0)
        # L2-normalize rows
        norms = np.linalg.norm(H_raw, axis=1, keepdims=True) + 1e-8
        H_norm = H_raw / norms
        h_t = torch.tensor(H_norm, dtype=torch.float32, device=device)

        log("INFO", "layer_start", f"Layer {layer} loaded",
            layer=layer, norm_mean=round(float(np.linalg.norm(H_norm, axis=1).mean()), 4))

        for fmt in FORMATS:
            D_raw = np.load(str(emb_dir / f"embeddings_{fmt}.npy")).astype(np.float32)
            D_raw = np.nan_to_num(D_raw, nan=0.0)
            d_norms = np.linalg.norm(D_raw, axis=1, keepdims=True) + 1e-8
            D_norm = D_raw / d_norms
            D_t = torch.tensor(D_norm, dtype=torch.float32, device=device)

            num_concepts, embed_dim = D_norm.shape
            hidden_dim = H_norm.shape[1]
            config_key = f"layer_{layer}_{fmt}_{encoder_type}"
            log("INFO", "config_start", f"Config: {config_key}",
                hidden_dim=hidden_dim, embed_dim=embed_dim, num_concepts=num_concepts,
                mlp_hidden=MLP_HIDDEN if mlp else None, contrastive_mus=CONTRASTIVE_MUS)

            best_lam_result = None

            for lam, mu in [(l, m) for l in LAMBDAS for m in CONTRASTIVE_MUS]:
                # Skip if already checkpointed from a previous run
                ck = ckpt_key(layer, fmt, lam, mu)
                if ck.exists():
                    entry = json.loads(ck.read_text())
                    log("INFO", "skip", f"Already done: layer {layer} {fmt} lam={lam} mu={mu}",
                        top5_acc=entry.get("top5_acc"))
                    if best_lam_result is None or entry["top5_acc"] > best_lam_result["top5_acc"]:
                        best_lam_result = entry
                    continue
                # Build encoder fresh for each lambda
                if mlp:
                    # 2-layer MLP: expand → ReLU → project to concept space
                    # Hidden dim 4096 > residual stream 3584 to decode superposition
                    encoder = nn.Sequential(
                        nn.Linear(hidden_dim, MLP_HIDDEN),
                        nn.ReLU(),
                        nn.Linear(MLP_HIDDEN, num_concepts),
                    ).to(device)
                else:
                    encoder = nn.Linear(hidden_dim, num_concepts).to(device)

                needs_proj = hidden_dim != embed_dim
                proj = nn.Linear(hidden_dim, embed_dim).to(device) if needs_proj else None

                # Frozen SNOMED decoder
                D_buf = D_t.clone()

                params = list(encoder.parameters()) + (list(proj.parameters()) if proj else [])
                optimizer = torch.optim.Adam(params, lr=LR)

                run_key = f"{config_key} lam={lam} mu={mu}"
                t0 = time.time()
                for epoch in range(EPOCHS):
                    encoder.train()
                    if proj: proj.train()
                    perm = torch.randperm(len(h_t), device=device)
                    epoch_loss = 0.0
                    steps = 0
                    for i in range(0, len(h_t), BATCH_SIZE):
                        idx = perm[i: i + BATCH_SIZE]
                        bh = h_t[idx]
                        batch_labels = torch.tensor(labels[idx.cpu().numpy()], device=device)

                        acts = torch.relu(encoder(bh))           # (B, concepts)
                        h_recon = acts @ D_buf                   # (B, embed_dim)
                        h_target = proj(bh) if proj else bh      # (B, embed_dim)

                        # Reconstruction: cosine similarity between sparse recon and projected h
                        ht_n = nn.functional.normalize(h_target, dim=-1)
                        hr_n = nn.functional.normalize(h_recon + 1e-8, dim=-1)
                        cos_loss = (1 - (ht_n * hr_n).sum(dim=-1)).mean()
                        l1_loss = acts.abs().mean()

                        # Contrastive (InfoNCE): proj(h_i) should rank D[i] highest
                        if mu > 0:
                            ht_n2 = nn.functional.normalize(h_target, dim=-1)
                            D_n2  = nn.functional.normalize(D_buf, dim=-1)
                            logits = ht_n2 @ D_n2.T / TAU        # (B, num_concepts)
                            cont_loss = nn.functional.cross_entropy(logits, batch_labels)
                        else:
                            cont_loss = torch.tensor(0.0, device=device)

                        loss = cos_loss + lam * l1_loss + mu * cont_loss

                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                        optimizer.step()

                        epoch_loss += loss.item()
                        steps += 1

                    if (epoch + 1) % 100 == 0:
                        log("PROGRESS", "epoch", f"{run_key} epoch {epoch+1}/{EPOCHS}",
                            layer=layer, fmt=fmt, lam=lam, mu=mu, epoch=epoch+1,
                            loss=round(epoch_loss / steps, 6),
                            elapsed_s=round(time.time() - t0, 1))

                # Evaluate — retrieval: does acts @ D rank concept i in top-k?
                encoder.eval()
                if proj: proj.eval()
                with torch.no_grad():
                    acts_all = torch.relu(encoder(h_t)).cpu().numpy()

                D_np = D_norm  # frozen decoder matrix, already numpy
                ml0 = mean_l0(acts_all)
                entry = {
                    "layer": layer, "fmt": fmt, "lam": lam, "mu": mu,
                    "encoder": encoder_type,
                    "top1_acc":  top_k_retrieval_acc(acts_all, D_np, labels, 1),
                    "top5_acc":  top_k_retrieval_acc(acts_all, D_np, labels, 5),
                    "top10_acc": top_k_retrieval_acc(acts_all, D_np, labels, 10),
                    "mean_l0": round(ml0, 2),
                }
                log("RESULT", "lambda_result", run_key,
                    **{k: round(v, 4) if isinstance(v, float) else v for k, v in entry.items()})

                # Save checkpoint immediately so restarts skip this config
                ckpt_key(layer, fmt, lam, mu).write_text(json.dumps(entry))
                vol.commit()

                if ml0 < L0_THRESH:
                    if best_lam_result is None or entry["top5_acc"] > best_lam_result["top5_acc"]:
                        best_lam_result = entry

            chosen = best_lam_result or entry
            all_results.append(chosen)
            if best is None or chosen["top5_acc"] > best["top5_acc"]:
                best = chosen

    # Decision
    t5 = best["top5_acc"]
    if t5 >= 0.60:
        rec = "PROCEED_TO_PHASE_2"
        reasoning = f"Top-5 accuracy {t5:.0%} on layer {best['layer']} {best['fmt']} exceeds 60% threshold."
    elif t5 >= 0.30:
        rec = "NEEDS_NONLINEAR_ENCODER"
        reasoning = f"Top-5 accuracy {t5:.0%} below 60% — try MLP encoder."
    else:
        rec = "ALIGNMENT_INSUFFICIENT"
        reasoning = f"Top-5 accuracy {t5:.0%} below 30% — alignment signal weak."

    summary = {
        "best_config": best,
        "all_configs": all_results,
        "recommendation": rec,
        "reasoning": reasoning,
    }

    fname = f"results_summary{suffix}.json"
    (out / fname).write_text(json.dumps(summary, indent=2))
    vol.commit()
    log("INFO", "done", "Training complete", recommendation=rec)
    return json.dumps(summary)


@app.local_entrypoint()
def main(isolation: bool = False, mlp: bool = False, dry_run: bool = False) -> None:
    mode = "isolation" if isolation else "named"
    enc  = "mlp" if mlp else "linear"
    print(f"[INFO] SCM-AE training | mode={mode} encoder={enc}{'  [DRY RUN]' if dry_run else ''}")
    results_json = run_training.remote(isolation=isolation, mlp=mlp, dry_run=dry_run)
    data = json.loads(results_json)

    suffix = ("_iso" if isolation else "") + ("_mlp" if mlp else "")
    out = LOCAL_ROOT / "results" / f"results_5k{suffix}_summary.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, indent=2))

    print("\n" + "=" * 55)
    if "recommendation" in data:
        best = data["best_config"]
        print(f"Recommendation : {data['recommendation']}")
        print(f"Reasoning      : {data['reasoning']}")
        print(f"Best layer     : {best['layer']} | {best['fmt']} | λ={best['lam']}")
        print(f"Top-5 accuracy : {best['top5_acc']}")
        print(f"Mean L0        : {best['mean_l0']}")
    print("=" * 55)
    print(f"Results saved  → {out}")
