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


def clinical_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("233604007", preferred_term="Pneumonia", semantic_tag="disorder")
    graph.add_node("39607008", preferred_term="Lung structure", semantic_tag="body structure")
    graph.add_node("73211009", preferred_term="Type 2 diabetes mellitus", semantic_tag="disorder")
    graph.add_node("38341003", preferred_term="Hypertension", semantic_tag="disorder")
    graph.add_node("69896004", preferred_term="Rheumatoid arthritis", semantic_tag="disorder")
    graph.add_node("23583003", preferred_term="Inflammation", semantic_tag="morphologic abnormality")
    graph.add_edge("233604007", "39607008", rel_type="FINDING_SITE")
    graph.add_edge("69896004", "23583003", rel_type="ASSOCIATED_MORPHOLOGY")
    return graph


def test_text_to_graph_finds_pneumonia_and_lung_edge() -> None:
    module = load_module("text_to_graph", Path("gm-vae/text_to_graph.py"))

    result = module.text_to_partial_graph("Patient with pneumonia affecting the lungs", clinical_graph())

    terms = {entity["term"] for entity in result["entities"]}
    assert "Pneumonia" in terms
    assert "Lung structure" in terms
    assert result["partial_graph"]["edges"] >= 1


def test_text_to_graph_finds_diabetes_and_hypertension() -> None:
    module = load_module("text_to_graph", Path("gm-vae/text_to_graph.py"))

    result = module.text_to_partial_graph("55 year old male with type 2 diabetes and hypertension", clinical_graph())

    terms = {entity["term"] for entity in result["entities"]}
    assert "Type 2 diabetes mellitus" in terms
    assert "Hypertension" in terms


def test_text_to_graph_finds_rheumatoid_arthritis_edge() -> None:
    module = load_module("text_to_graph", Path("gm-vae/text_to_graph.py"))

    result = module.text_to_partial_graph("Rheumatoid arthritis with joint inflammation", clinical_graph())

    terms = {entity["term"] for entity in result["entities"]}
    assert "Rheumatoid arthritis" in terms
    assert result["partial_graph"]["edges"] >= 1
