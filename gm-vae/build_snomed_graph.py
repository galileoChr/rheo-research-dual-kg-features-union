"""Build a NetworkX graph from SNOMED CT RF2 Snapshot files."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import (  # noqa: E402
    extract_semantic_tag,
    load_config,
    log_json,
    normalize_rel_type,
    save_graph,
    strip_semantic_tag,
    write_json,
)

FSN_TYPE_ID = "900000000000003001"
IS_A_TYPE_ID = "116680003"
SOURCE_DB = "snomed_ct"


class KnowledgeGraphLoader(ABC):
    @abstractmethod
    def load_concepts(self) -> list[dict[str, str]]:
        """Returns list of {id, term, semantic_tag, source}."""

    @abstractmethod
    def load_relationships(self) -> list[dict[str, str]]:
        """Returns list of {source_id, target_id, rel_type, source_db}."""


class SnomedRF2Loader(KnowledgeGraphLoader):
    def __init__(self, rf2_dir: str):
        self.rf2_dir = Path(rf2_dir)
        self._concepts: pd.DataFrame | None = None
        self._fsn: pd.DataFrame | None = None
        self._term_by_concept_id: dict[str, str] | None = None
        self._rel_type_by_id: dict[str, str] | None = None

    def _find_one(self, pattern: str) -> Path:
        matches = sorted(glob.glob(os.path.join(str(self.rf2_dir), pattern)))
        if not matches:
            raise FileNotFoundError(f"No RF2 file matched {pattern!r} under {self.rf2_dir}")
        return Path(matches[0])

    @property
    def concept_file(self) -> Path:
        return self._find_one("Terminology/sct2_Concept_Snapshot_*.txt")

    @property
    def description_file(self) -> Path:
        return self._find_one("Terminology/sct2_Description_Snapshot*.txt")

    @property
    def relationship_file(self) -> Path:
        return self._find_one("Terminology/sct2_Relationship_Snapshot_*.txt")

    def _load_active_concepts_df(self) -> pd.DataFrame:
        if self._concepts is None:
            concepts = pd.read_csv(self.concept_file, sep="\t", dtype=str)
            self._concepts = concepts[concepts["active"] == "1"].copy()
        return self._concepts

    def _load_fsn_df(self) -> pd.DataFrame:
        if self._fsn is None:
            descriptions = pd.read_csv(self.description_file, sep="\t", dtype=str)
            self._fsn = descriptions[
                (descriptions["active"] == "1")
                & (descriptions["typeId"] == FSN_TYPE_ID)
            ].copy()
        return self._fsn

    def _term_map(self) -> dict[str, str]:
        if self._term_by_concept_id is None:
            fsn = self._load_fsn_df()
            self._term_by_concept_id = dict(zip(fsn["conceptId"], fsn["term"], strict=False))
        return self._term_by_concept_id

    def _relationship_type_map(self) -> dict[str, str]:
        if self._rel_type_by_id is None:
            term_map = self._term_map()
            self._rel_type_by_id = {
                concept_id: normalize_rel_type(term, concept_id)
                for concept_id, term in term_map.items()
            }
            self._rel_type_by_id[IS_A_TYPE_ID] = "IS_A"
        return self._rel_type_by_id

    def load_concepts(self) -> list[dict[str, str]]:
        active = self._load_active_concepts_df()
        term_map = self._term_map()
        concepts: list[dict[str, str]] = []
        for concept_id in active["id"]:
            fsn_term = term_map.get(concept_id, "")
            concepts.append(
                {
                    "id": concept_id,
                    "term": strip_semantic_tag(fsn_term) or fsn_term or concept_id,
                    "fsn": fsn_term,
                    "semantic_tag": extract_semantic_tag(fsn_term),
                    "source": SOURCE_DB,
                }
            )
        return concepts

    def load_relationships(self) -> list[dict[str, str]]:
        active_ids = set(self._load_active_concepts_df()["id"])
        rel_type_map = self._relationship_type_map()
        relationships = pd.read_csv(self.relationship_file, sep="\t", dtype=str)
        active_rels = relationships[relationships["active"] == "1"]
        output: list[dict[str, str]] = []
        for row in active_rels.itertuples(index=False):
            source_id = getattr(row, "sourceId")
            target_id = getattr(row, "destinationId")
            if source_id not in active_ids or target_id not in active_ids:
                continue
            type_id = getattr(row, "typeId")
            output.append(
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "rel_type": rel_type_map.get(type_id, type_id),
                    "rel_type_id": type_id,
                    "source_db": SOURCE_DB,
                }
            )
        return output


class KnowledgeGraphBuilder:
    def build(self, loader: KnowledgeGraphLoader) -> nx.DiGraph:
        graph = nx.DiGraph(source_db=SOURCE_DB)
        for concept in loader.load_concepts():
            concept_id = concept["id"]
            graph.add_node(
                concept_id,
                preferred_term=concept["term"],
                fsn=concept.get("fsn", ""),
                semantic_tag=concept["semantic_tag"],
                source_db=concept.get("source", SOURCE_DB),
            )
        for rel in loader.load_relationships():
            graph.add_edge(
                rel["source_id"],
                rel["target_id"],
                rel_type=rel["rel_type"],
                rel_type_id=rel.get("rel_type_id", ""),
                source_db=rel["source_db"],
            )
        return graph


def graph_stats(graph: nx.DiGraph) -> dict[str, Any]:
    edge_type_counts = Counter(data["rel_type"] for _, _, data in graph.edges(data=True))
    weak_components = nx.number_weakly_connected_components(graph) if graph.number_of_nodes() else 0
    strong_components = nx.number_strongly_connected_components(graph) if graph.number_of_nodes() else 0
    return {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "edge_type_distribution": dict(edge_type_counts.most_common()),
        "weakly_connected_components": weak_components,
        "strongly_connected_components": strong_components,
        "density": nx.density(graph),
    }


def print_summary(stats: dict[str, Any]) -> None:
    print(f"Nodes: {stats['node_count']:,}")
    print(f"Edges: {stats['edge_count']:,}")
    print("Top 10 edge types:")
    for rel_type, count in list(stats["edge_type_distribution"].items())[:10]:
        print(f"  {rel_type}: {count:,}")
    print(f"Weakly connected components: {stats['weakly_connected_components']:,}")
    print(f"Strongly connected components: {stats['strongly_connected_components']:,}")
    print(f"Density: {stats['density']:.8f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--rf2-dir", help="Path to SNOMED CT RF2 Snapshot directory")
    parser.add_argument("--output", help="Graph output path")
    parser.add_argument("--stats-output", help="Stats JSON output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    rf2_dir = args.rf2_dir or config["data"]["rf2_dir"]
    graph_path = args.output or config["data"]["graph_path"]
    stats_path = args.stats_output or config["data"]["stats_path"]

    log_json("INFO", "graph", "load", "Loading RF2 files", rf2_dir=rf2_dir)
    loader = SnomedRF2Loader(rf2_dir)
    graph = KnowledgeGraphBuilder().build(loader)
    stats = graph_stats(graph)
    save_graph(graph, graph_path)
    write_json(stats_path, stats)
    log_json(
        "RESULT",
        "graph",
        "build",
        "Graph built",
        nodes=stats["node_count"],
        edges=stats["edge_count"],
        graph_path=str(graph_path),
        stats_path=str(stats_path),
    )
    print_summary(stats)


if __name__ == "__main__":
    main()
