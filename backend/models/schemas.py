from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from pydantic import BaseModel


@dataclass
class SAEFeature:
    model: str
    layer: int
    index: int
    label: str
    activation_score: float
    top_activating_examples: List[str]

    @property
    def feature_id(self) -> str:
        return f"{self.model}:L{self.layer}:#{self.index}"


class Alignment(BaseModel):
    feature_id: str
    kg_node_id: str
    similarity_score: float
    aligned: bool


class KGNode(BaseModel):
    id: str
    label: str
    type: str
    ontology_code: Optional[str] = None
    description: Optional[str] = None


class KGEdge(BaseModel):
    source: str
    target: str
    relation: str


class DomainSubgraph(BaseModel):
    nodes: List[KGNode]
    edges: List[KGEdge]


class PipelineResult(BaseModel):
    query: str
    features: List[SAEFeature]
    alignments: List[Alignment]
    coherence_score: float
    grounded_path: List[str]
    noise_features: List[SAEFeature]
    domain_subgraph: DomainSubgraph
