from __future__ import annotations

import importlib.util
from pathlib import Path

from test_motif_format import sample_graph


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_decompose_ego_graph_produces_sequence() -> None:
    module = load_module("generate_assemblies", Path("gm-vae/generate_assemblies.py"))
    graph = sample_graph()
    vocabulary = [
        {
            "motif_id": "m001",
            "frequency": 10,
            "informativeness_score": 10.0,
            "pattern": {
                "nodes": [
                    {"role": "A", "semantic_tag": "disorder"},
                    {"role": "B", "semantic_tag": "body structure"},
                ],
                "edges": [{"source": "A", "target": "B", "type": "FINDING_SITE"}],
            },
        },
        {
            "motif_id": "m002",
            "frequency": 10,
            "informativeness_score": 8.0,
            "pattern": {
                "nodes": [
                    {"role": "A", "semantic_tag": "body structure"},
                    {"role": "B", "semantic_tag": "body structure"},
                ],
                "edges": [{"source": "A", "target": "B", "type": "IS_A"}],
            },
        },
    ]

    assembly = module.decompose_ego_graph(graph, "100", vocabulary, radius=2, max_ego_nodes=10)

    assert assembly is not None
    assert assembly["coverage"] > 0
    assert assembly["sequence"]
    assert assembly["sequence"][0]["motif_id"] in {"m001", "m002"}


def test_split_assemblies_is_reproducible() -> None:
    module = load_module("generate_assemblies", Path("gm-vae/generate_assemblies.py"))
    assemblies = [{"center_sctid": str(i), "sequence": []} for i in range(20)]

    split_a = module.split_assemblies(assemblies, seed=42)
    split_b = module.split_assemblies(assemblies, seed=42)

    assert split_a == split_b
    assert [len(part) for part in split_a] == [14, 3, 3]
