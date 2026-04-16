from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from models.schemas import Alignment, DomainSubgraph, PipelineResult, SAEFeature
from services.alignment import align_features_to_kg, compute_coherence
from services.kg_service import KGService
from services.neuronpedia import NeuronpediaClient

BASE_DIR = Path(__file__).resolve().parent
KG_PATH = BASE_DIR / "data" / "domain_kg.json"


def create_app(mock_mode: bool = False) -> FastAPI:
    app = FastAPI(title="Dual-KG Mechanistic Explainability Demo")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    kg_service = KGService(KG_PATH)
    neuronpedia = NeuronpediaClient(mock_mode=mock_mode)

    @app.on_event("startup")
    def _startup() -> None:
        kg_service.load()
        kg_service.build_embeddings()

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "kg_nodes": len(kg_service.nodes),
            "embeddings_loaded": len(kg_service.node_embeddings) > 0,
            "mock_mode": mock_mode,
        }

    @app.get("/api/kg/subgraph")
    def get_subgraph(center: str, hops: int = 2) -> Dict[str, Any]:
        subgraph = kg_service.get_subgraph(center=center, hops=hops)
        return subgraph.model_dump()

    @app.post("/api/query")
    def query(payload: Dict[str, Any]) -> Dict[str, Any]:
        term = payload.get("query", "")
        model = payload.get("model", "gemma-2-2b")
        threshold = float(payload.get("threshold", 0.45))
        top_k = int(payload.get("top_k", 15))

        result = neuronpedia.search(term, model=model)
        features = result.features[:top_k]

        node_ids, node_matrix = kg_service.get_node_embeddings_matrix()
        alignments = align_features_to_kg(
            features=features,
            node_ids=node_ids,
            node_matrix=node_matrix,
            embed_fn=kg_service.embedding_model.encode,  # type: ignore[arg-type]
            threshold=threshold,
        )
        coherence = compute_coherence(alignments, kg_service.graph)
        noise_features = [f for f, a in zip(features, alignments) if not a.aligned]
        center = term if term in kg_service.graph else "sepsis"
        domain_subgraph = kg_service.get_subgraph(center=center, hops=2)

        response = PipelineResult(
            query=term,
            features=features,
            alignments=alignments,
            coherence_score=coherence.score,
            grounded_path=coherence.grounded_path,
            noise_features=noise_features,
            domain_subgraph=domain_subgraph,
        )
        return _serialize_pipeline(response)

    return app


def _serialize_feature(feature: SAEFeature) -> Dict[str, Any]:
    return {
        "model": feature.model,
        "layer": feature.layer,
        "index": feature.index,
        "label": feature.label,
        "activation_score": feature.activation_score,
        "top_activating_examples": feature.top_activating_examples,
        "feature_id": feature.feature_id,
    }


def _serialize_pipeline(pipeline: PipelineResult) -> Dict[str, Any]:
    return {
        "query": pipeline.query,
        "features": [_serialize_feature(f) for f in pipeline.features],
        "alignments": [a.model_dump() for a in pipeline.alignments],
        "coherence_score": pipeline.coherence_score,
        "grounded_path": pipeline.grounded_path,
        "noise_features": [_serialize_feature(f) for f in pipeline.noise_features],
        "domain_subgraph": pipeline.domain_subgraph.model_dump(),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual-KG backend server")
    parser.add_argument("--mock", action="store_true", help="Use mock Neuronpedia data")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


if __name__ == "__main__":
    import uvicorn

    args = _parse_args()
    os.environ["DUAL_KG_MOCK"] = "1" if args.mock else "0"
    app = create_app(mock_mode=args.mock)
    uvicorn.run(app, host=args.host, port=args.port)


app = create_app(mock_mode=os.getenv("DUAL_KG_MOCK", "0") == "1")
