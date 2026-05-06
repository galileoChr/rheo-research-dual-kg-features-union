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


def token_set(text: str) -> set[str]:
    return {token for token in text.lower().split() if len(token) > 3}


def lexical_overlap(a: str, b: str) -> float:
    left = token_set(a)
    right = token_set(b)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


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
    seen: set[tuple[str, str, str]] = set()

    def add_edge(source: str, target: str, edge_type: str, weight: float, reason: str) -> None:
        if source == target:
            return
        key = (source, target, edge_type)
        if key in seen:
            return
        seen.add(key)
        edges.append({"source": source, "target": target, "type": edge_type, "weight": round(weight, 4), "reason": reason})

    for section_frames in by_section.values():
        ordered = sorted(section_frames, key=lambda frame: (frame["passage_id"], frame["sentence_index"]))
        for left, right in zip(ordered, ordered[1:], strict=False):
            add_edge(left["frame_id"], right["frame_id"], "text_adjacency", 0.25, "adjacent in section")

    for anchor, linked_frames in by_anchor.items():
        if len(linked_frames) < 2:
            continue
        for left, right in combinations(linked_frames[:25], 2):
            add_edge(left["frame_id"], right["frame_id"], "shared_anchor", 0.75, anchor)
            add_edge(right["frame_id"], left["frame_id"], "shared_anchor", 0.75, anchor)

    for left, right in combinations(frames, 2):
        transition = ROLE_TRANSITIONS.get((left["role"], right["role"]))
        if transition:
            shared = set(left["anchors"]) & set(right["anchors"])
            if shared or left["section"] == right["section"]:
                add_edge(left["frame_id"], right["frame_id"], f"role_{transition}", 0.65 + min(len(shared), 3) * 0.1, ", ".join(sorted(shared)) or "same section")
        overlap = lexical_overlap(left["text"], right["text"])
        if overlap >= 0.18:
            add_edge(left["frame_id"], right["frame_id"], "lexical_attention", overlap, "high lexical overlap")
            add_edge(right["frame_id"], left["frame_id"], "lexical_attention", overlap, "high lexical overlap")

    return {"nodes": nodes, "edges": edges}
