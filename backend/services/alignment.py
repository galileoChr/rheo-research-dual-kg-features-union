from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from models.schemas import Alignment, SAEFeature


@dataclass
class CoherenceResult:
    score: float
    grounded_path: List[str]


def compute_feature_embeddings(
    features: List[SAEFeature],
    embed_fn,
) -> np.ndarray:
    texts = [feature.label for feature in features]
    return embed_fn(texts, normalize_embeddings=True)


def align_features_to_kg(
    features: List[SAEFeature],
    node_ids: List[str],
    node_matrix: np.ndarray,
    embed_fn,
    threshold: float,
) -> List[Alignment]:
    if not features or node_matrix.size == 0:
        return []
    feature_embeddings = compute_feature_embeddings(features, embed_fn)
    sims = cosine_similarity(feature_embeddings, node_matrix)
    alignments: List[Alignment] = []
    for feat, sim_row in zip(features, sims):
        best_idx = int(np.argmax(sim_row))
        best_score = float(sim_row[best_idx])
        alignments.append(
            Alignment(
                feature_id=feat.feature_id,
                kg_node_id=node_ids[best_idx],
                similarity_score=best_score,
                aligned=best_score >= threshold,
            )
        )
    return alignments


def compute_coherence(
    alignments: List[Alignment],
    graph,
    hop_radius: int = 2,
) -> CoherenceResult:
    aligned_nodes = [a.kg_node_id for a in alignments if a.aligned]
    if len(aligned_nodes) <= 1:
        return CoherenceResult(score=0.0, grounded_path=aligned_nodes)

    # Find largest neighborhood overlap among aligned nodes.
    neighborhoods = []
    for node in aligned_nodes:
        if node not in graph:
            continue
        nodes = set([node])
        frontier = set([node])
        for _ in range(hop_radius):
            next_frontier = set()
            for n in frontier:
                next_frontier.update(graph.neighbors(n))
            nodes.update(next_frontier)
            frontier = next_frontier
        neighborhoods.append(nodes)

    if not neighborhoods:
        return CoherenceResult(score=0.0, grounded_path=aligned_nodes)

    overlap = set.intersection(*neighborhoods) if len(neighborhoods) > 1 else neighborhoods[0]
    coherence = len(overlap) / len(set(aligned_nodes))

    grounded_path = list(overlap)[: min(8, len(overlap))]
    return CoherenceResult(score=float(coherence), grounded_path=grounded_path)
