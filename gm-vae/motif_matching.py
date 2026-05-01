"""Motif pattern matching helpers shared across Phase 1 scripts."""

from __future__ import annotations

from itertools import permutations
from typing import Any

import networkx as nx


def motif_edge_types(motif: dict[str, Any]) -> set[str]:
    return {edge["type"] for edge in motif["pattern"]["edges"]}


def is_pure_isa_motif(motif: dict[str, Any]) -> bool:
    edge_types = motif_edge_types(motif)
    return bool(edge_types) and edge_types == {"IS_A"}


def motif_roles(motif: dict[str, Any]) -> list[str]:
    return [node["role"] for node in motif["pattern"]["nodes"]]


def motif_role_tags(motif: dict[str, Any]) -> dict[str, str]:
    return {node["role"]: node["semantic_tag"] for node in motif["pattern"]["nodes"]}


def graph_node_payload(graph: nx.DiGraph, node_id: str) -> dict[str, str]:
    data = graph.nodes[node_id]
    return {
        "sctid": str(node_id),
        "term": data.get("preferred_term", ""),
        "semantic_tag": data.get("semantic_tag", "unknown"),
    }


def motif_max_example_degree(graph: nx.DiGraph, motif: dict[str, Any]) -> int:
    max_degree = 0
    for example in motif.get("examples", []):
        for payload in example.values():
            sctid = str(payload.get("sctid", ""))
            if graph.has_node(sctid):
                max_degree = max(max_degree, int(graph.degree(sctid)))
    return max_degree


def edge_key(source: str, rel_type: str, target: str) -> tuple[str, str, str]:
    return (str(source), str(rel_type), str(target))


def edges_for_binding(
    graph: nx.DiGraph,
    motif: dict[str, Any],
    binding: dict[str, str],
) -> list[tuple[str, str, str]] | None:
    placed = []
    for edge in motif["pattern"]["edges"]:
        source = binding[edge["source"]]
        target = binding[edge["target"]]
        if not graph.has_edge(source, target):
            return None
        rel_type = graph.edges[source, target].get("rel_type", "UNKNOWN")
        if rel_type != edge["type"]:
            return None
        placed.append(edge_key(source, rel_type, target))
    return placed


def find_motif_matches(
    graph: nx.DiGraph,
    motif: dict[str, Any],
    candidate_nodes: list[str] | None = None,
    uncovered_edges: set[tuple[str, str, str]] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return concrete bindings for a motif pattern in a small graph.

    This intentionally favors simplicity over subgraph-isomorphism machinery because Phase 1
    motifs are tiny. The caller should pass small ego graphs.
    """

    roles = motif_roles(motif)
    role_tags = motif_role_tags(motif)
    nodes = candidate_nodes or list(graph.nodes())
    candidates_by_role = {
        role: [
            node
            for node in nodes
            if graph.nodes[node].get("semantic_tag", "unknown") == role_tags[role]
        ]
        for role in roles
    }
    if any(not candidates_by_role[role] for role in roles):
        return []

    matches: list[dict[str, Any]] = []

    def backtrack(index: int, binding: dict[str, str], used: set[str]) -> None:
        if limit is not None and len(matches) >= limit:
            return
        if index == len(roles):
            placed = edges_for_binding(graph, motif, binding)
            if not placed:
                return
            if uncovered_edges is not None and not all(edge in uncovered_edges for edge in placed):
                return
            matches.append(
                {
                    "nodes_placed": dict(binding),
                    "edges_placed": [list(edge) for edge in placed],
                }
            )
            return
        role = roles[index]
        for node in candidates_by_role[role]:
            if node in used:
                continue
            binding[role] = node
            used.add(node)
            backtrack(index + 1, binding, used)
            used.remove(node)
            del binding[role]

    # Two-node motifs with repeated semantic tags are common; this keeps ordering explicit.
    if len(roles) <= 5:
        backtrack(0, {}, set())
    else:
        for assignment in permutations(nodes, len(roles)):
            binding = dict(zip(roles, assignment, strict=False))
            placed = edges_for_binding(graph, motif, binding)
            if placed:
                matches.append({"nodes_placed": binding, "edges_placed": [list(edge) for edge in placed]})
                if limit is not None and len(matches) >= limit:
                    break
    return matches
