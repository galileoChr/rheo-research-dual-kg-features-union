"""Domain KG loader and embedding helper."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class KGNode:
    id: str
    label: str
    type: str
    ontology_code: Optional[str]
    description: str


class DomainKG:
    def __init__(self, path: str | Path, model_name: str = "all-MiniLM-L6-v2"):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Domain KG not found: {self.path}")
        self.graph = nx.DiGraph()
        self.nodes: Dict[str, KGNode] = {}
        self._load()
        self.encoder = SentenceTransformer(model_name)
        self._embeddings: Dict[str, np.ndarray] = {}
        self._matrix: Optional[np.ndarray] = None
        self._matrix_ids: List[str] = []

    def _load(self) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        for node in data.get("nodes", []):
            kg_node = KGNode(
                id=node["id"],
                label=node["label"],
                type=node.get("type", "concept"),
                ontology_code=node.get("ontology_code"),
                description=node.get("description", ""),
            )
            self.nodes[kg_node.id] = kg_node
            self.graph.add_node(kg_node.id, **node)
        for edge in data.get("edges", []):
            self.graph.add_edge(edge["source"], edge["target"], relation=edge.get("relation", "related_to"))

    def all_nodes(self) -> List[KGNode]:
        return list(self.nodes.values())

    def get_node(self, node_id: str) -> KGNode:
        return self.nodes[node_id]

    def get_neighborhood(self, node_id: str, hops: int = 2) -> List[KGNode]:
        if node_id not in self.graph:
            return []
        nodes = nx.single_source_shortest_path_length(self.graph.to_undirected(), node_id, cutoff=hops)
        return [self.nodes[n] for n in nodes.keys() if n in self.nodes]

    def find_path(self, src: str, dst: str) -> List[str]:
        try:
            return nx.shortest_path(self.graph, src, dst)
        except nx.NetworkXNoPath:
            return []

    def encode(self, texts: Iterable[str], normalize_embeddings: bool = False) -> np.ndarray:
        return self.encoder.encode(
            list(texts),
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def ensure_embeddings(self, normalize: bool = True) -> None:
        if self._embeddings:
            return
        texts = [f"{n.label}. {n.description}".strip() for n in self.nodes.values()]
        ids = [n.id for n in self.nodes.values()]
        vectors = self.encode(texts, normalize_embeddings=normalize)
        self._embeddings = {node_id: vec for node_id, vec in zip(ids, vectors)}
        self._matrix = vectors
        self._matrix_ids = ids

    def embeddings(self) -> Dict[str, np.ndarray]:
        self.ensure_embeddings()
        return self._embeddings

    def embedding_matrix(self) -> Tuple[np.ndarray, List[str]]:
        self.ensure_embeddings()
        assert self._matrix is not None
        return self._matrix, self._matrix_ids

