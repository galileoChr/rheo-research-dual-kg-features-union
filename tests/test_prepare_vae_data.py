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


def test_tensorize_assemblies_shapes() -> None:
    module = load_module("prepare_vae_data", Path("gm-vae/prepare_vae_data.py"))
    assemblies = [
        {
            "sequence": [
                {
                    "motif_id": "m001",
                    "anchor_sctid": None,
                    "nodes_placed": {"A": "100", "B": "200"},
                    "edges_placed": [["100", "FINDING_SITE", "200"]],
                },
                {
                    "motif_id": "m002",
                    "anchor_sctid": "200",
                    "nodes_placed": {"A": "200", "B": "300"},
                    "edges_placed": [["200", "IS_A", "300"]],
                },
            ]
        }
    ]

    tensors = module.tensorize_assemblies(
        assemblies,
        motif_to_idx={"m001": 0, "m002": 1},
        edge_to_idx={"FINDING_SITE": 0, "IS_A": 1},
        max_sequence_length=4,
    )

    assert tuple(tensors["motif_ids"].shape) == (1, 4)
    assert tensors["motif_ids"][0, 0].item() == 0
    assert tensors["motif_ids"][0, 2].item() == 2
    assert tensors["anchor_ids"][0, 1].item() == 1
