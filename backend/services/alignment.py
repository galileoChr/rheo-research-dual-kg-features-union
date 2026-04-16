from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from models.schemas import Alignment, SAEFeature


def align_features(
    features: List[SAEFeature],
    node_ids: List[str],
    node_matrix: np.ndarray,
    embed_fn,
    threshold: float,
) -> Tuple[List[Alignment], np.ndarray]:
    if not features or node_matrix.size == 0:
        return [], np.empty((0, 0))
    labels = [f.label for f in features]
    feature_vectors = embed_fn(labels)
    sims = cosine_similarity(feature_vectors, node_matrix)
    alignments: List[Alignment] = []
    for feature, row in zip(features, sims):
        best_idx = int(np.argmax(row))
        best_score = float(row[best_idx])
        alignments.append(
            Alignment(
                feature_id=feature.feature_id,
                kg_node_id=node_ids[best_idx] if best_score >= threshold else None,
                similarity=best_score,
                aligned=best_score >= threshold,
            )
        )
    return alignments, sims
