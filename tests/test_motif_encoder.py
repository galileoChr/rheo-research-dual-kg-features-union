from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_motif_encoder_output_shape() -> None:
    module = load_module("motif_encoder", Path("gm-vae/motif_encoder.py"))
    motifs = [
        {
            "motif_id": f"m{i:03d}",
            "pattern": {
                "nodes": [
                    {"role": "A", "semantic_tag": "disorder"},
                    {"role": "B", "semantic_tag": "body structure"},
                    {"role": "C", "semantic_tag": "body structure"},
                ],
                "edges": [
                    {"source": "A", "target": "B", "type": "FINDING_SITE"},
                    {"source": "B", "target": "C", "type": "IS_A"},
                ],
            },
        }
        for i in range(100)
    ]
    semantic_tags, edge_types = module.vocabularies_from_motifs(motifs)
    encoder = module.MotifEncoder(semantic_tags, edge_types)

    with torch.no_grad():
        encoded = encoder(motifs)

    assert tuple(encoded.shape) == (100, 256)


def test_gm_vae_forward_shape() -> None:
    module = load_module("gm_vae", Path("gm-vae/gm_vae.py"))
    model = module.GMVAE(
        num_motifs=12,
        num_edge_types=4,
        max_anchor_positions=8,
        transformer_layers=1,
        transformer_heads=4,
        feedforward_dim=128,
    )
    motif_ids = torch.randint(0, 12, (3, 8))
    anchor_ids = torch.randint(0, 8, (3, 8))
    edge_type_ids = torch.randint(0, 4, (3, 8))

    outputs = model(motif_ids, anchor_ids, edge_type_ids)

    assert tuple(outputs["motif_logits"].shape) == (3, 8, 13)
    assert tuple(outputs["anchor_logits"].shape) == (3, 8, 9)
    assert tuple(outputs["mu"].shape) == (3, 128)
