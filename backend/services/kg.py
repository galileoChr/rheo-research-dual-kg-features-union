from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from models.schemas import KGNode


class KGService:
    def __init__(self, kg_path: Path, embedding_model: str) -> None:
        self.kg_path = kg_path
        self.embedding_model_name = embedding_model
        self.graph = nx.DiGraph()
        self.nodes: Dict[str, KGNode] = {}
        self.embeddings: Dict[str, np.ndarray] = {}
        self._model = None
        self._vectorizer: TfidfVectorizer | None = None
        self._backend = "sentence-transformers"

    def load(self) -> None:
        data = json.loads(self.kg_path.read_text(encoding="utf-8"))
        for node in data.get("nodes", []):
            kg_node = KGNode(**node)
            self.nodes[kg_node.id] = kg_node
            self.graph.add_node(kg_node.id)
        for edge in data.get("edges", []):
            self.graph.add_edge(edge["source"], edge["target"], relation=edge["relation"])

    def build_embeddings(self) -> None:
        node_ids = list(self.nodes.keys())
        texts = [
            f"{self.nodes[node_id].label}. {self.nodes[node_id].description}".strip()
            for node_id in node_ids
        ]
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.embedding_model_name)
            vectors = self._model.encode(texts, normalize_embeddings=True)
            self._backend = "sentence-transformers"
        except Exception:
            self._vectorizer = TfidfVectorizer()
            vectors = self._vectorizer.fit_transform(texts).toarray()
            self._backend = "tf-idf"
        for node_id, vec in zip(node_ids, vectors):
            self.embeddings[node_id] = np.array(vec, dtype=np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._backend == "sentence-transformers":
            if not self._model:
                raise RuntimeError("Embedding model not initialized")
            return self._model.encode(texts, normalize_embeddings=True)
        if not self._vectorizer:
            raise RuntimeError("TF-IDF model not initialized")
        return self._vectorizer.transform(texts).toarray()

    @property
    def backend(self) -> str:
        return self._backend

    def get_node(self, node_id: str) -> KGNode | None:
        return self.nodes.get(node_id)

    def get_neighborhood(self, node_id: str, hops: int = 2) -> List[KGNode]:
        if node_id not in self.graph:
            return []
        nodes = {node_id}
        frontier = {node_id}
        for _ in range(hops):
            next_frontier = set()
            for node in frontier:
                next_frontier.update(self.graph.successors(node))
                next_frontier.update(self.graph.predecessors(node))
            nodes.update(next_frontier)
            frontier = next_frontier
        return [self.nodes[n] for n in nodes if n in self.nodes]

    def all_embeddings(self) -> Dict[str, np.ndarray]:
        return self.embeddings

    def find_path(self, from_id: str, to_id: str) -> List[str]:
        if from_id not in self.graph or to_id not in self.graph:
            return []
        try:
            return nx.shortest_path(self.graph, from_id, to_id)
        except nx.NetworkXNoPath:
            return []
