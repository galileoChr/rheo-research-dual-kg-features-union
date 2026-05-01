from __future__ import annotations

import importlib.util
from pathlib import Path

import networkx as nx


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sample_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("100", preferred_term="Pneumonia", semantic_tag="disorder", source_db="snomed_ct")
    graph.add_node("101", preferred_term="Asthma", semantic_tag="disorder", source_db="snomed_ct")
    graph.add_node("200", preferred_term="Lung structure", semantic_tag="body structure", source_db="snomed_ct")
    graph.add_node("300", preferred_term="Thoracic structure", semantic_tag="body structure", source_db="snomed_ct")
    graph.add_edge("100", "200", rel_type="FINDING_SITE", source_db="snomed_ct")
    graph.add_edge("101", "200", rel_type="FINDING_SITE", source_db="snomed_ct")
    graph.add_edge("200", "300", rel_type="IS_A", source_db="snomed_ct")
    return graph


def test_motif_schema_and_unique_ids() -> None:
    module = load_module("extract_motifs", Path("gm-vae/extract_motifs.py"))
    graph = sample_graph()

    motifs, summary = module.extract_motifs(graph, min_support=1, max_motif_size=3, max_examples=5)

    ids = [motif["motif_id"] for motif in motifs]
    assert len(ids) == len(set(ids))
    assert summary["total_motifs_found"] == len(motifs)
    assert summary["coverage"] == 1.0
    for motif in motifs:
        assert motif["size"] >= 2
        assert len(motif["pattern"]["nodes"]) >= 2
        assert len(motif["pattern"]["edges"]) >= 1
        assert motif["examples"]


def test_motif_examples_use_real_sctids() -> None:
    module = load_module("extract_motifs", Path("gm-vae/extract_motifs.py"))
    graph = sample_graph()
    motifs, _ = module.extract_motifs(graph, min_support=1, max_motif_size=3, max_examples=5)
    graph_ids = set(graph.nodes)

    for motif in motifs:
        for example in motif["examples"]:
            for payload in example.values():
                assert payload["sctid"] in graph_ids
