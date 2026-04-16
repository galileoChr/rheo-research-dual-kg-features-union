from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

from models.schemas import DomainSubgraph, KGEdge, KGNode


class KGService:
    def __init__(self, kg_path: Path, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.kg_path = kg_path
        self.model_name = model_name
        self.graph = nx.Graph()
        self.nodes: Dict[str, KGNode] = {}
        self.edges: List[KGEdge] = []
        self.node_embeddings: Dict[str, np.ndarray] = {}
        self.embedding_model: SentenceTransformer | None = None

    def load(self) -> None:
        data = json.loads(self.kg_path.read_text(encoding="utf-8"))
        for node in data.get("nodes", []):
            kg_node = KGNode(**node)
            self.nodes[kg_node.id] = kg_node
            self.graph.add_node(kg_node.id, **kg_node.model_dump())
        for edge in data.get("edges", []):
            kg_edge = KGEdge(**edge)
            self.edges.append(kg_edge)
            self.graph.add_edge(kg_edge.source, kg_edge.target, relation=kg_edge.relation)

    def build_embeddings(self) -> None:
        self.embedding_model = SentenceTransformer(self.model_name)
        node_ids = list(self.nodes.keys())
        texts = [
            f"{self.nodes[node_id].label}. {self.nodes[node_id].description or ''}".strip()
            for node_id in node_ids
        ]
        embeddings = self.embedding_model.encode(texts, normalize_embeddings=True)
        for node_id, emb in zip(node_ids, embeddings):
            self.node_embeddings[node_id] = np.array(emb, dtype=np.float32)

    def get_subgraph(self, center: str, hops: int = 2) -> DomainSubgraph:
        if center not in self.graph:
            return DomainSubgraph(nodes=[], edges=[])
        nodes = set([center])
        for _ in range(hops):
            neighbors = set()
            for node in nodes:
                neighbors.update(self.graph.neighbors(node))
            nodes.update(neighbors)
        sub_nodes = [self.nodes[node_id] for node_id in nodes if node_id in self.nodes]
        sub_edges = []
        for edge in self.edges:
            if edge.source in nodes and edge.target in nodes:
                sub_edges.append(edge)
        return DomainSubgraph(nodes=sub_nodes, edges=sub_edges)

    def get_node_embeddings_matrix(self) -> Tuple[List[str], np.ndarray]:
        node_ids = list(self.node_embeddings.keys())
        if not node_ids:
            return [], np.zeros((0, 384), dtype=np.float32)
        matrix = np.vstack([self.node_embeddings[node_id] for node_id in node_ids])
        return node_ids, matrix
