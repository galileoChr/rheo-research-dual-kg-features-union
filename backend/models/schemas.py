from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel


class QueryRequest(BaseModel):
    prompt: str
    model: Literal["gemma-2-2b", "mock"] = "mock"
    threshold: float = 0.45
    top_k: int = 10


class SAEFeature(BaseModel):
    feature_id: str
    model: str
    layer: int
    index: int
    label: str
    activation: float
    top_examples: Optional[list[str]] = None


class KGNode(BaseModel):
    id: str
    label: str
    type: str
    ontology_code: Optional[str]
    description: str


class Alignment(BaseModel):
    feature_id: str
    kg_node_id: Optional[str]
    similarity: float
    aligned: bool


class Segment(BaseModel):
    id: int
    text: str
    label: str
    anchor_tokens: list[str]
    features: list[SAEFeature]
    alignments: list[Alignment]
    grounding_score: float
    grounding_entropy: float
    kg_path: list[str]
    interpretation: str


class PipelineResult(BaseModel):
    prompt: str
    response: str
    segments: list[Segment]
    aggregate_grounding: float
    noise_features: list[SAEFeature]
    methodology_version: str = "1.0"
