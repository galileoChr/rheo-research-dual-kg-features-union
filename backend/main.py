from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import config
from models.schemas import PipelineResult, QueryRequest, Segment
from services.alignment import align_features
from services.features import FeatureService
from services.grounding import compute_grounding
from services.kg import KGService
from services.segmentation import segment_response

app = FastAPI(title="Dual-KG Grounding Demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

kg_service = KGService(config.KG_PATH, config.EMBEDDING_MODEL)
feature_service = FeatureService(config.MOCK_FEATURES_PATH)

_start_time = time.time()


@app.on_event("startup")
def startup() -> None:
    kg_service.load()
    kg_service.build_embeddings()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "kg_nodes": len(kg_service.nodes),
        "embeddings_ready": len(kg_service.embeddings) > 0,
        "embedding_backend": kg_service.backend,
        "uptime": round(time.time() - _start_time, 2),
    }


@app.get("/api/kg/subgraph")
def subgraph(center: str, hops: int = 2) -> Dict[str, Any]:
    nodes = kg_service.get_neighborhood(center, hops=hops)
    node_ids = {n.id for n in nodes}
    edges = []
    for u, v, data in kg_service.graph.edges(data=True):
        if u in node_ids and v in node_ids:
            edges.append({"source": u, "target": v, "relation": data.get("relation", "")})
    return {"nodes": [n.model_dump() for n in nodes], "edges": edges}


@app.post("/api/analyze")
def analyze(req: QueryRequest) -> PipelineResult:
    prompt = req.prompt
    response = config.DEMO_RESPONSE
    segments = segment_response(response)

    node_ids = list(kg_service.embeddings.keys())
    node_matrix = np.vstack([kg_service.embeddings[n] for n in node_ids]) if node_ids else np.empty((0, 0))

    aggregate_scores = []
    noise_features = []

    for segment in segments:
        features = feature_service.get_features(prompt, req.model, req.top_k)
        alignments, _ = align_features(
            features=features,
            node_ids=node_ids,
            node_matrix=node_matrix,
            embed_fn=kg_service.encode,
            threshold=req.threshold,
        )

        grounding_score, grounding_entropy = compute_grounding(alignments, kg_service.graph)
        segment.features = features
        segment.alignments = alignments
        segment.grounding_score = grounding_score
        segment.grounding_entropy = grounding_entropy
        segment.kg_path = _build_path(alignments)
        segment.interpretation = _interpret_segment(segment)

        aggregate_scores.append(grounding_score)
        noise_features.extend([f for f, a in zip(features, alignments) if not a.aligned])

    aggregate_grounding = sum(aggregate_scores) / len(aggregate_scores) if aggregate_scores else 0.0

    return PipelineResult(
        prompt=prompt,
        response=response,
        segments=segments,
        aggregate_grounding=aggregate_grounding,
        noise_features=noise_features,
    )


def _build_path(alignments: list) -> list[str]:
    aligned = [a for a in alignments if a.aligned and a.kg_node_id]
    if len(aligned) < 2:
        return []
    a = aligned[0].kg_node_id
    b = aligned[1].kg_node_id
    if not a or not b:
        return []
    return kg_service.find_path(a, b)


def _interpret_segment(segment: Segment) -> str:
    score = segment.grounding_score
    if score >= 0.75:
        return "High grounding: features converge on a consistent clinical pathway."
    if score >= 0.45:
        return "Moderate grounding: some alignment with clinical concepts, but dispersed."
    return "Low grounding: features are scattered or unaligned, suggesting weak grounding."
