"""Grounding score and coherence metrics."""

from __future__ import annotations

from typing import Dict, Iterable, List

import networkx as nx
import numpy as np
from scipy.stats import entropy


def compute_grounding(
    alignments: List[Dict],
    kg: nx.DiGraph,
) -> Dict:
    if not alignments:
        return {
            "score": 0.0,
            "entropy": 0.0,
            "alignment_rate": 0.0,
            "concentration": 0.0,
            "coherence": 0.0,
            "aligned_nodes": [],
        }

    aligned = [a for a in alignments if a.get("aligned")]
    alignment_rate = len(aligned) / len(alignments)

    if not aligned:
        return {
            "score": 0.0,
            "entropy": 0.0,
            "alignment_rate": 0.0,
            "concentration": 0.0,
            "coherence": 0.0,
            "aligned_nodes": [],
        }

    node_weights: Dict[str, float] = {}
    for a in aligned:
        node_id = a.get("kg_node_id")
        if not node_id:
            continue
        node_weights[node_id] = node_weights.get(node_id, 0.0) + float(a.get("similarity", 0.0))

    probs = np.array(list(node_weights.values()), dtype=np.float64)
    probs = probs / probs.sum()

    raw_entropy = float(entropy(probs, base=2)) if probs.size else 0.0
    max_entropy = np.log2(len(probs)) if len(probs) > 1 else 1.0
    normalized_entropy = raw_entropy / max_entropy if max_entropy > 0 else 0.0
    concentration = 1.0 - normalized_entropy

    coherence = _subgraph_coherence(list(node_weights.keys()), kg)

    score = 0.7 * (alignment_rate * concentration) + 0.3 * coherence

    return {
        "score": float(np.clip(score, 0.0, 1.0)),
        "entropy": raw_entropy,
        "alignment_rate": alignment_rate,
        "concentration": concentration,
        "coherence": coherence,
        "aligned_nodes": list(node_weights.keys()),
    }


def _subgraph_coherence(node_ids: Iterable[str], kg: nx.DiGraph) -> float:
    node_list = list(node_ids)
    if len(node_list) < 2:
        return 1.0

    undirected = kg.to_undirected()
    pairs = 0
    connected_pairs = 0
    for i, a in enumerate(node_list):
        for b in node_list[i + 1 :]:
            pairs += 1
            try:
                dist = nx.shortest_path_length(undirected, a, b)
                if dist <= 2:
                    connected_pairs += 1
            except nx.NetworkXNoPath:
                pass

    return connected_pairs / pairs if pairs else 1.0

