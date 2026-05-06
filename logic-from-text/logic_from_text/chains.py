"""Find document-logic chains in a layered frame graph."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

START_ROLES = {"background", "definition", "evidence", "method"}
END_ROLES = {"recommendation", "gap", "result"}
VALUABLE_EDGE_TYPES = {
    "role_supports",
    "role_reveals",
    "role_produces",
    "role_indicates",
    "role_motivates",
    "shared_anchor",
}


def find_logic_chains(graph: dict[str, Any], max_depth: int = 4, max_chains: int = 100) -> list[dict[str, Any]]:
    nodes = {node["id"]: node for node in graph["nodes"]}
    outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in graph["edges"]:
        outgoing[edge["source"]].append(edge)

    chains = []
    for start_id, start in nodes.items():
        if start["role"] not in START_ROLES:
            continue
        queue = deque([(start_id, [], {start_id})])
        while queue and len(chains) < max_chains:
            current, path_edges, seen = queue.popleft()
            if path_edges:
                current_node = nodes[current]
                edge_types = {edge["type"] for edge in path_edges}
                if current_node["role"] in END_ROLES and edge_types & VALUABLE_EDGE_TYPES:
                    frame_ids = [start_id] + [edge["target"] for edge in path_edges]
                    chains.append(
                        {
                            "chain_id": f"lc{len(chains):03d}",
                            "length": len(path_edges),
                            "roles": [nodes[frame_id]["role"] for frame_id in frame_ids],
                            "frames": [
                                {
                                    "frame_id": frame_id,
                                    "role": nodes[frame_id]["role"],
                                    "section": nodes[frame_id]["section"],
                                    "text": nodes[frame_id]["text"],
                                }
                                for frame_id in frame_ids
                            ],
                            "edges": path_edges,
                            "chain_type": classify_chain([nodes[frame_id]["role"] for frame_id in frame_ids]),
                        }
                    )
            if len(path_edges) >= max_depth:
                continue
            for edge in sorted(outgoing[current], key=lambda item: -item["weight"]):
                if edge["target"] in seen:
                    continue
                queue.append((edge["target"], path_edges + [edge], seen | {edge["target"]}))
    return chains


def classify_chain(roles: list[str]) -> str:
    role_tuple = tuple(roles)
    if "method" in role_tuple and "result" in role_tuple:
        return "method_result_chain"
    if "evidence" in role_tuple and "recommendation" in role_tuple:
        return "evidence_recommendation_chain"
    if "background" in role_tuple and "gap" in role_tuple:
        return "background_gap_chain"
    if "result" in role_tuple and "gap" in role_tuple:
        return "implementation_gap_chain"
    if "definition" in role_tuple:
        return "definition_chain"
    return "document_logic_chain"
