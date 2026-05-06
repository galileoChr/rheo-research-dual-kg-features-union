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

ROLE_TRANSITION_BONUS = {
    ("method", "result"): 0.35,
    ("result", "gap"): 0.32,
    ("evidence", "recommendation"): 0.34,
    ("gap", "recommendation"): 0.28,
    ("background", "gap"): 0.18,
    ("background", "recommendation"): 0.18,
    ("definition", "method"): 0.16,
}


def chain_score(roles: list[str], edges: list[dict[str, Any]]) -> float:
    if not edges:
        return 0.0
    avg_weight = sum(edge["weight"] for edge in edges) / len(edges)
    multi_step_bonus = min(0.35, 0.12 * max(0, len(edges) - 1))
    role_bonus = 0.0
    for left, right in zip(roles, roles[1:], strict=False):
        role_bonus += ROLE_TRANSITION_BONUS.get((left, right), 0.0)
    weak_single_penalty = 0.35 if len(edges) == 1 and edges[0]["type"] == "shared_anchor" and edges[0]["weight"] < 0.55 else 0.0
    generic_single_penalty = 0.2 if len(edges) == 1 and edges[0]["reason"] in {"af", "atrial fibrillation"} else 0.0
    return round(avg_weight + multi_step_bonus + role_bonus - weak_single_penalty - generic_single_penalty, 4)


def is_substantive_chain(roles: list[str], edges: list[dict[str, Any]]) -> bool:
    if not edges:
        return False
    if len(edges) == 1:
        edge = edges[0]
        if edge["type"] == "shared_anchor" and edge["weight"] < 0.62:
            return False
        if edge["reason"] in {"af", "atrial fibrillation"}:
            return False
    return True


def find_logic_chains(graph: dict[str, Any], max_depth: int = 4, max_chains: int = 100) -> list[dict[str, Any]]:
    nodes = {node["id"]: node for node in graph["nodes"]}
    outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in graph["edges"]:
        outgoing[edge["source"]].append(edge)

    candidates = []
    for start_id, start in nodes.items():
        if start["role"] not in START_ROLES:
            continue
        queue = deque([(start_id, [], {start_id})])
        while queue:
            current, path_edges, seen = queue.popleft()
            if path_edges:
                current_node = nodes[current]
                edge_types = {edge["type"] for edge in path_edges}
                if current_node["role"] in END_ROLES and edge_types & VALUABLE_EDGE_TYPES:
                    frame_ids = [start_id] + [edge["target"] for edge in path_edges]
                    roles = [nodes[frame_id]["role"] for frame_id in frame_ids]
                    if not is_substantive_chain(roles, path_edges):
                        pass
                    else:
                        candidates.append(
                            {
                                "chain_id": "",
                                "length": len(path_edges),
                                "roles": roles,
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
                                "score": chain_score(roles, path_edges),
                                "chain_type": classify_chain(roles),
                            }
                        )
            if len(path_edges) >= max_depth:
                continue
            for edge in sorted(outgoing[current], key=lambda item: -item["weight"]):
                if edge["target"] in seen:
                    continue
                queue.append((edge["target"], path_edges + [edge], seen | {edge["target"]}))
    candidates.sort(key=lambda chain: (-chain["score"], -chain["length"], chain["chain_type"], chain["frames"][0]["frame_id"]))
    chains = candidates[:max_chains]
    for index, chain in enumerate(chains):
        chain["chain_id"] = f"lc{index:03d}"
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
