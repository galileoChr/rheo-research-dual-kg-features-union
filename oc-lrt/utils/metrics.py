"""Evaluation metrics for SCM-AE alignment."""

from __future__ import annotations

import numpy as np


def top_k_accuracy(activations: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Fraction of samples where the true concept index is in the top-k activations."""
    top_k_indices = np.argpartition(activations, -k, axis=1)[:, -k:]
    hits = sum(labels[i] in top_k_indices[i] for i in range(len(labels)))
    return hits / len(labels)


def mean_l0(activations: np.ndarray, threshold: float = 0.0) -> float:
    """Average number of non-zero (above threshold) activations per sample."""
    return float(np.mean(np.sum(activations > threshold, axis=1)))


def median_l0(activations: np.ndarray, threshold: float = 0.0) -> float:
    """Median number of non-zero activations per sample."""
    return float(np.median(np.sum(activations > threshold, axis=1)))


def parent_hit_rate(
    activations: np.ndarray,
    labels: np.ndarray,
    parent_map: dict[int, list[int]],
    k: int = 5,
) -> float:
    """
    Fraction of samples where the true concept OR any IS-A parent is in top-k.
    parent_map: {concept_row_idx -> [parent_row_idx, ...]}
    """
    top_k_indices = np.argpartition(activations, -k, axis=1)[:, -k:]
    hits = 0
    for i, label in enumerate(labels):
        candidates = {label} | set(parent_map.get(int(label), []))
        if candidates & set(top_k_indices[i]):
            hits += 1
    return hits / len(labels)
