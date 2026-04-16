from __future__ import annotations

import numpy as np

from models.schemas import Alignment


def compute_grounding(alignments: list[Alignment], kg) -> tuple[float, float]:
    if len(alignments) == 0:
        return 0.0, 0.0

    aligned = [a for a in alignments if a.aligned and a.kg_node_id]

    alignment_rate = len(aligned) / len(alignments)

    if len(aligned) > 0:
        node_weights: dict[str, float] = {}
        for a in aligned:
            node_weights[a.kg_node_id] = node_weights.get(a.kg_node_id, 0.0) + a.similarity

        probs = np.array(list(node_weights.values()), dtype=np.float32)
        probs = probs / probs.sum()
        raw_ent = _entropy_base2(probs)
        max_ent = np.log2(len(probs)) if len(probs) > 1 else 1.0
        normalized_ent = raw_ent / max_ent if max_ent > 0 else 0.0
        concentration = 1.0 - normalized_ent
    else:
        concentration = 0.0
        raw_ent = 0.0

    grounding = alignment_rate * concentration

    if len(aligned) >= 2:
        aligned_node_ids = list({a.kg_node_id for a in aligned if a.kg_node_id})
        coherence_bonus = _subgraph_coherence(aligned_node_ids, kg)
        grounding = 0.7 * grounding + 0.3 * coherence_bonus

    return float(np.clip(grounding, 0, 1)), float(raw_ent)


def _entropy_base2(probs: np.ndarray) -> float:
    probs = probs[probs > 0]
    if probs.size == 0:
        return 0.0
    return float(-np.sum(probs * np.log2(probs)))


def _subgraph_coherence(node_ids: list[str], kg) -> float:
    if len(node_ids) < 2:
        return 1.0

    import networkx as nx

    pairs = 0
    connected_pairs = 0
    undirected = kg.to_undirected()
    for i, a in enumerate(node_ids):
        for b in node_ids[i + 1 :]:
            pairs += 1
            try:
                d = nx.shortest_path_length(undirected, a, b)
                if d <= 2:
                    connected_pairs += 1
            except nx.NetworkXNoPath:
                pass
    return connected_pairs / pairs if pairs > 0 else 1.0
