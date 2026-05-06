"""Build layered document-logic graphs from frames."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

ROLE_TRANSITIONS = {
    ("background", "recommendation"): "motivates",
    ("background", "gap"): "sets_context_for",
    ("evidence", "recommendation"): "supports",
    ("evidence", "gap"): "reveals",
    ("method", "result"): "produces",
    ("result", "gap"): "indicates",
    ("gap", "recommendation"): "motivates",
    ("definition", "method"): "defines_input_for",
    ("recommendation", "gap"): "contrasted_by",
}

GENERIC_ANCHORS = {
    "af",
    "atrial fibrillation",
    "clinical guidelines",
    "guideline",
    "guidelines",
    "risk",
    "stroke",
    "bleeding",
    "gps",
    "general practitioners",
    "recommendations",
}

ROLE_EDGE_BASE = {
    "role_supports": 0.86,
    "role_reveals": 0.84,
    "role_produces": 0.88,
    "role_indicates": 0.86,
    "role_motivates": 0.82,
    "role_sets_context_for": 0.62,
    "role_defines_input_for": 0.74,
    "role_contrasted_by": 0.72,
}


def token_set(text: str) -> set[str]:
    return {token for token in text.lower().split() if len(token) > 3}


def lexical_overlap(a: str, b: str) -> float:
    left = token_set(a)
    right = token_set(b)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def anchor_specificity(anchor: str) -> float:
    normalized = anchor.lower().strip()
    if normalized in GENERIC_ANCHORS:
        return 0.18
    token_count = len(normalized.split())
    has_number = any(char.isdigit() for char in normalized)
    if has_number:
        return 0.95
    if token_count >= 4:
        return 0.88
    if token_count == 3:
        return 0.74
    if token_count == 2:
        return 0.58
    return 0.35


def shared_anchor_weight(anchor: str) -> float:
    return 0.25 + 0.65 * anchor_specificity(anchor)


def role_edge_weight(edge_type: str, shared: set[str]) -> float:
    base = ROLE_EDGE_BASE.get(edge_type, 0.65)
    if not shared:
        return base
    specificity_bonus = min(0.18, max(anchor_specificity(anchor) for anchor in shared) * 0.18)
    multi_anchor_bonus = min(0.08, 0.025 * (len(shared) - 1))
    return min(0.98, base + specificity_bonus + multi_anchor_bonus)


def build_logic_graph(frames: list[dict[str, Any]]) -> dict[str, Any]:
    nodes = [
        {
            "id": frame["frame_id"],
            "role": frame["role"],
            "section": frame["section"],
            "passage_id": frame["passage_id"],
            "text": frame["text"],
            "anchors": frame["anchors"],
            "numbers": frame["numbers"],
        }
        for frame in frames
    ]
    by_anchor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_section: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in frames:
        by_section[frame["section"]].append(frame)
        for anchor in frame["anchors"]:
            by_anchor[anchor].append(frame)

    edges: list[dict[str, Any]] = []
    seen: dict[tuple[str, str, str], int] = {}

    def add_edge(source: str, target: str, edge_type: str, weight: float, reason: str) -> None:
        if source == target:
            return
        key = (source, target, edge_type)
        rounded_weight = round(weight, 4)
        if key in seen:
            existing = edges[seen[key]]
            if rounded_weight > existing["weight"]:
                existing["weight"] = rounded_weight
                existing["reason"] = reason
            return
        seen[key] = len(edges)
        edges.append({"source": source, "target": target, "type": edge_type, "weight": rounded_weight, "reason": reason})

    for section_frames in by_section.values():
        ordered = sorted(section_frames, key=lambda frame: (frame["passage_id"], frame["sentence_index"]))
        for left, right in zip(ordered, ordered[1:], strict=False):
            add_edge(left["frame_id"], right["frame_id"], "text_adjacency", 0.25, "adjacent in section")

    for anchor, linked_frames in by_anchor.items():
        if len(linked_frames) < 2:
            continue
        for left, right in combinations(linked_frames[:25], 2):
            weight = shared_anchor_weight(anchor)
            add_edge(left["frame_id"], right["frame_id"], "shared_anchor", weight, anchor)
            add_edge(right["frame_id"], left["frame_id"], "shared_anchor", weight, anchor)

    for left, right in combinations(frames, 2):
        transition = ROLE_TRANSITIONS.get((left["role"], right["role"]))
        if transition:
            shared = set(left["anchors"]) & set(right["anchors"])
            if shared or left["section"] == right["section"]:
                edge_type = f"role_{transition}"
                add_edge(left["frame_id"], right["frame_id"], edge_type, role_edge_weight(edge_type, shared), ", ".join(sorted(shared)) or "same section")
        overlap = lexical_overlap(left["text"], right["text"])
        if overlap >= 0.18:
            add_edge(left["frame_id"], right["frame_id"], "lexical_attention", overlap, "high lexical overlap")
            add_edge(right["frame_id"], left["frame_id"], "lexical_attention", overlap, "high lexical overlap")

    return {"nodes": nodes, "edges": edges}
