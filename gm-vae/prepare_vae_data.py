"""Convert assembly JSON files into tensors for GM-VAE training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import load_config, log_json  # noqa: E402


def edge_type_for_step(step: dict[str, Any], edge_to_idx: dict[str, int]) -> int:
    edges = step.get("edges_placed", [])
    if not edges:
        return 0
    return edge_to_idx.get(edges[0][1], 0)


def tensorize_assemblies(
    assemblies: list[dict[str, Any]],
    motif_to_idx: dict[str, int],
    edge_to_idx: dict[str, int],
    max_sequence_length: int,
):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to prepare VAE tensor datasets") from exc

    n = len(assemblies)
    motif_pad = len(motif_to_idx)
    anchor_pad = max_sequence_length
    motif_ids = torch.full((n, max_sequence_length), motif_pad, dtype=torch.long)
    anchor_ids = torch.full((n, max_sequence_length), anchor_pad, dtype=torch.long)
    edge_type_ids = torch.zeros((n, max_sequence_length), dtype=torch.long)
    padding_mask = torch.ones((n, max_sequence_length), dtype=torch.bool)

    for row, assembly in enumerate(assemblies):
        placed_order: list[str] = []
        for col, step in enumerate(assembly.get("sequence", [])[:max_sequence_length]):
            motif_ids[row, col] = motif_to_idx.get(step["motif_id"], motif_pad)
            anchor = step.get("anchor_sctid")
            if anchor in placed_order and placed_order.index(anchor) < max_sequence_length:
                anchor_ids[row, col] = placed_order.index(anchor)
            else:
                anchor_ids[row, col] = anchor_pad
            edge_type_ids[row, col] = edge_type_for_step(step, edge_to_idx)
            padding_mask[row, col] = False
            for sctid in step.get("nodes_placed", {}).values():
                if sctid not in placed_order:
                    placed_order.append(sctid)

    return {
        "motif_ids": motif_ids,
        "anchor_ids": anchor_ids,
        "edge_type_ids": edge_type_ids,
        "target_motif_ids": motif_ids.clone(),
        "target_anchor_ids": anchor_ids.clone(),
        "padding_mask": padding_mask,
        "num_motifs": len(motif_to_idx),
        "num_edge_types": len(edge_to_idx),
    }


def write_tensors(payload: dict[str, Any], path: str | Path) -> None:
    import torch

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--vocabulary")
    parser.add_argument("--train")
    parser.add_argument("--val")
    parser.add_argument("--test")
    parser.add_argument("--output-dir", default="gm-vae/data/vae_tensors")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    vocabulary = json.loads(Path(args.vocabulary or config["data"]["motif_vocabulary_path"]).read_text())
    motif_to_idx = {motif["motif_id"]: idx for idx, motif in enumerate(vocabulary)}
    edge_types = sorted({edge["type"] for motif in vocabulary for edge in motif["pattern"]["edges"]})
    edge_to_idx = {edge_type: idx for idx, edge_type in enumerate(edge_types)}
    max_len = int(config["training"]["max_sequence_length"])
    output_dir = Path(args.output_dir)
    for split, path in {
        "train": args.train or config["data"]["assemblies_train_path"],
        "val": args.val or config["data"]["assemblies_val_path"],
        "test": args.test or config["data"]["assemblies_test_path"],
    }.items():
        assemblies = json.loads(Path(path).read_text())
        tensors = tensorize_assemblies(assemblies, motif_to_idx, edge_to_idx, max_len)
        write_tensors(tensors, output_dir / f"{split}_tensors.pt")
        log_json("RESULT", "prepare", split, "Tensor split written", split=split, rows=len(assemblies))


if __name__ == "__main__":
    main()
