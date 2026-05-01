"""Modal training entrypoint for the GM-VAE."""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "gm-vae-train"
VOLUME_NAME = "gm-vae-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.3.1", "numpy==1.26.4", "pyyaml")
    .add_local_file(Path(__file__).with_name("gm_vae.py"), remote_path="/root/gm_vae.py")
    .add_local_file(Path(__file__).with_name("prepare_vae_data.py"), remote_path="/root/prepare_vae_data.py")
    .add_local_file(Path(__file__).with_name("gm_vae_utils.py"), remote_path="/root/gm_vae_utils.py")
    .add_local_file(Path(__file__).with_name("motif_encoder.py"), remote_path="/root/motif_encoder.py")
)


@app.function(image=image, gpu="A10G", volumes={"/vol": vol}, timeout=7200)
def train(config_json: str = "{}") -> str:
    import datetime
    import sys
    import torch
    import torch.nn.functional as F

    config = json.loads(config_json) if config_json else {}

    def log(level: str, epoch: int, **kwargs) -> None:
        record = {
            "ts": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": level,
            "module": "train",
            "epoch": epoch,
        }
        record.update(kwargs)
        print(json.dumps(record), file=sys.stderr, flush=True)

    # The volume contract is intentionally simple: upload prepared tensors before training.
    data_dir = Path("/vol/data")
    train_path = data_dir / "train_tensors.pt"
    val_path = data_dir / "val_tensors.pt"

    import importlib.util

    spec = importlib.util.spec_from_file_location("gm_vae", "/root/gm_vae.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("gm_vae.py must be mounted or copied into the Modal image")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    prep_spec = importlib.util.spec_from_file_location("prepare_vae_data", "/root/prepare_vae_data.py")
    if prep_spec is None or prep_spec.loader is None:
        raise RuntimeError("prepare_vae_data.py must be mounted or copied into the Modal image")
    prep_module = importlib.util.module_from_spec(prep_spec)
    prep_spec.loader.exec_module(prep_module)

    enc_spec = importlib.util.spec_from_file_location("motif_encoder", "/root/motif_encoder.py")
    if enc_spec is None or enc_spec.loader is None:
        raise RuntimeError("motif_encoder.py must be mounted or copied into the Modal image")
    enc_module = importlib.util.module_from_spec(enc_spec)
    enc_spec.loader.exec_module(enc_module)

    if not train_path.exists() or not val_path.exists():
        vocab_path = data_dir / "motif_vocabulary.json"
        assemblies_train_path = data_dir / "assemblies_train.json"
        assemblies_val_path = data_dir / "assemblies_val.json"
        if not vocab_path.exists() or not assemblies_train_path.exists() or not assemblies_val_path.exists():
            raise FileNotFoundError(
                "Expected tensors or JSON inputs under /vol/data: motif_vocabulary.json, "
                "assemblies_train.json, assemblies_val.json"
            )
        vocabulary = json.loads(vocab_path.read_text())
        motif_to_idx = {motif["motif_id"]: idx for idx, motif in enumerate(vocabulary)}
        edge_types = sorted({edge["type"] for motif in vocabulary for edge in motif["pattern"]["edges"]})
        edge_to_idx = {edge_type: idx for idx, edge_type in enumerate(edge_types)}
        max_len = int(config.get("max_sequence_length", 30))
        train_payload = prep_module.tensorize_assemblies(
            json.loads(assemblies_train_path.read_text()), motif_to_idx, edge_to_idx, max_len
        )
        val_payload = prep_module.tensorize_assemblies(
            json.loads(assemblies_val_path.read_text()), motif_to_idx, edge_to_idx, max_len
        )
        torch.save(train_payload, train_path)
        torch.save(val_payload, val_path)
        vol.commit()

    train_data = torch.load(train_path)
    val_data = torch.load(val_path)

    vocab_path = data_dir / "motif_vocabulary.json"
    vocabulary = json.loads(vocab_path.read_text()) if vocab_path.exists() else []
    semantic_tags, enc_edge_types = enc_module.vocabularies_from_motifs(vocabulary)
    motif_encoder = enc_module.MotifEncoder(semantic_tags, enc_edge_types).cuda()

    model = module.GMVAE(
        num_motifs=train_data["num_motifs"],
        num_edge_types=train_data["num_edge_types"],
        max_anchor_positions=train_data["motif_ids"].shape[1],
    ).cuda()
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(motif_encoder.parameters()),
        lr=float(config.get("learning_rate", 3e-4)),
    )
    epochs = int(config.get("epochs", 200))
    batch_size = int(config.get("batch_size", 64))
    best_val = float("inf")
    ckpt_dir = Path("/vol/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def run_epoch(data, train_mode: bool, beta: float):
        model.train(train_mode)
        motif_encoder.train(train_mode)
        n = data["motif_ids"].shape[0]
        total_loss = total_recon = total_kl = motif_correct = anchor_correct = total_tokens = 0.0
        for start in range(0, n, batch_size):
            batch = {key: value[start:start + batch_size].cuda() if torch.is_tensor(value) else value for key, value in data.items()}
            motif_vectors = motif_encoder(vocabulary) if vocabulary else None
            outputs = model(batch["motif_ids"], batch["anchor_ids"], batch["edge_type_ids"], batch.get("padding_mask"), motif_vectors=motif_vectors)
            motif_loss = F.cross_entropy(outputs["motif_logits"].transpose(1, 2), batch["target_motif_ids"])
            anchor_loss = F.cross_entropy(outputs["anchor_logits"].transpose(1, 2), batch["target_anchor_ids"])
            recon = motif_loss + anchor_loss
            kl = module.kl_divergence(outputs["mu"], outputs["log_var"])
            loss = recon + beta * kl
            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                total_loss += float(loss.item())
                total_recon += float(recon.item())
                total_kl += float(kl.item())
                motif_correct += (outputs["motif_logits"].argmax(-1) == batch["target_motif_ids"]).sum().item()
                anchor_correct += (outputs["anchor_logits"].argmax(-1) == batch["target_anchor_ids"]).sum().item()
                total_tokens += batch["target_motif_ids"].numel()
        steps = max(1, (n + batch_size - 1) // batch_size)
        return {
            "loss": total_loss / steps,
            "recon": total_recon / steps,
            "kl": total_kl / steps,
            "motif_accuracy": motif_correct / max(1, total_tokens),
            "anchor_accuracy": anchor_correct / max(1, total_tokens),
        }

    for epoch in range(1, epochs + 1):
        beta = module.beta_for_epoch(epoch, 0.0, 1.0, 50)
        train_metrics = run_epoch(train_data, True, beta)
        val_metrics = run_epoch(val_data, False, beta)
        log(
            "RESULT",
            epoch,
            train_loss=train_metrics["loss"],
            recon_loss=train_metrics["recon"],
            kl_loss=train_metrics["kl"],
            beta=beta,
            val_loss=val_metrics["loss"],
            val_recon=val_metrics["recon"],
            val_kl=val_metrics["kl"],
            motif_accuracy=val_metrics["motif_accuracy"],
            anchor_accuracy=val_metrics["anchor_accuracy"],
        )
        checkpoint = {
            "model": model.state_dict(),
            "motif_encoder": motif_encoder.state_dict(),
        }
        if epoch % 20 == 0:
            torch.save(checkpoint, ckpt_dir / f"epoch_{epoch}.pt")
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(checkpoint, ckpt_dir / "best_model.pt")
    vol.commit()
    return json.dumps({"best_val_loss": best_val})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    config = {"epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr}
    train.remote(config_json=json.dumps(config))
