from __future__ import annotations

import importlib.util
from pathlib import Path

import networkx as nx

from test_loader import write_rf2_snapshot


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_graph_builder_adds_attributes_and_connectivity(tmp_path: Path) -> None:
    module = load_module("build_snomed_graph", Path("gm-vae/build_snomed_graph.py"))
    rf2_dir = write_rf2_snapshot(tmp_path / "Snapshot")

    graph = module.KnowledgeGraphBuilder().build(module.SnomedRF2Loader(str(rf2_dir)))

    assert graph.number_of_nodes() == 5
    assert graph.number_of_edges() == 2
    assert graph.nodes["100"]["preferred_term"] == "Pneumonia"
    assert graph.nodes["100"]["semantic_tag"] == "disorder"
    assert graph.edges["100", "200"]["rel_type"] == "FINDING_SITE"
    assert nx.number_weakly_connected_components(graph) == 3


def test_graph_stats_include_edge_type_distribution(tmp_path: Path) -> None:
    module = load_module("build_snomed_graph", Path("gm-vae/build_snomed_graph.py"))
    rf2_dir = write_rf2_snapshot(tmp_path / "Snapshot")
    graph = module.KnowledgeGraphBuilder().build(module.SnomedRF2Loader(str(rf2_dir)))

    stats = module.graph_stats(graph)

    assert stats["node_count"] == 5
    assert stats["edge_count"] == 2
    assert stats["edge_type_distribution"]["FINDING_SITE"] == 1
    assert stats["edge_type_distribution"]["IS_A"] == 1
