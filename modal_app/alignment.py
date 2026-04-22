"""Feature-to-KG alignment using cosine similarity."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .kg import DomainKG


def align_features(
    features: List[Dict],
    kg: DomainKG,
    threshold: float = 0.45,
) -> Tuple[List[Dict], np.ndarray]:
    labels = [f.get("alignment_text") or f.get("label", "") for f in features]
    if not labels:
        return [], np.zeros((0, 0), dtype=np.float32)

    kg_matrix, kg_ids = kg.embedding_matrix()
    feature_vecs = kg.encode(labels, normalize_embeddings=True)
    sims = cosine_similarity(feature_vecs, kg_matrix)

    alignments: List[Dict] = []
    for i, feature in enumerate(features):
        row = sims[i]
        best_idx = int(np.argmax(row))
        best_score = float(row[best_idx])
        aligned = best_score >= threshold
        alignments.append(
            {
                "feature_id": feature.get("feature_id"),
                "kg_node_id": kg_ids[best_idx] if aligned else None,
                "similarity": best_score,
                "aligned": aligned,
            }
        )

    return alignments, sims
