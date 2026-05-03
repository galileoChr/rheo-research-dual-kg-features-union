"""Generate motif assembly sequences from SNOMED ego graphs."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import mean
from typing import Any

import networkx as nx

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import load_config, load_graph, log_json, write_json  # noqa: E402
from motif_matching import edge_key, find_motif_matches  # noqa: E402


def motif_signature(motif: dict[str, Any]) -> tuple[Any, ...]:
    nodes = {node["role"]: node["semantic_tag"] for node in motif["pattern"]["nodes"]}
    edges = motif["pattern"]["edges"]
    if len(nodes) == 2 and len(edges) == 1:
        edge = edges[0]
        return ("edge", nodes[edge["source"]], edge["type"], nodes[edge["target"]])
    if len(nodes) == 3 and len(edges) == 2:
        sources = [edge["source"] for edge in edges]
        targets = [edge["target"] for edge in edges]
        all_roles = set(nodes)
        for role in all_roles:
            outgoing = [edge for edge in edges if edge["source"] == role]
            incoming = [edge for edge in edges if edge["target"] == role]
            if len(outgoing) == 2 or len(incoming) == 2 or len(outgoing) + len(incoming) == 2:
                arms = []
                for edge in edges:
                    if edge["source"] == role:
                        arms.append(("out", edge["type"], nodes[edge["target"]]))
                    elif edge["target"] == role:
                        arms.append(("in", edge["type"], nodes[edge["source"]]))
                    else:
                        arms = []
                        break
                if len(arms) == 2:
                    arm_1, arm_2 = sorted(arms)
                    return ("star", nodes[role], *arm_1, *arm_2)
        for middle in all_roles:
            incoming = [edge for edge in edges if edge["target"] == middle]
            outgoing = [edge for edge in edges if edge["source"] == middle]
            if len(incoming) == 1 and len(outgoing) == 1:
                left = incoming[0]["source"]
                right = outgoing[0]["target"]
                return (
                    "path",
                    nodes[left],
                    incoming[0]["type"],
                    nodes[middle],
                    outgoing[0]["type"],
                    nodes[right],
                )
    return ("unknown", motif["motif_id"])


def build_vocabulary_index(vocabulary: list[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, Any]]:
    indexed: dict[tuple[Any, ...], dict[str, Any]] = {}
    for motif in sorted(
        vocabulary,
        key=lambda item: (-item.get("informativeness_score", 0.0), -item.get("frequency", 0), item["motif_id"]),
    ):
        indexed.setdefault(motif_signature(motif), motif)
    return indexed


def graph_edge_keys(graph: nx.DiGraph) -> set[tuple[str, str, str]]:
    return {
        edge_key(source, data.get("rel_type", "UNKNOWN"), target)
        for source, target, data in graph.edges(data=True)
    }


def ego_subgraph(graph: nx.DiGraph, center: str, radius: int, max_nodes: int) -> nx.DiGraph | None:
    undirected = graph.to_undirected(as_view=True)
    nodes = nx.single_source_shortest_path_length(undirected, center, cutoff=radius)
    if len(nodes) > max_nodes:
        return None
    return graph.subgraph(nodes.keys()).copy()


def match_best_motif(
    subgraph: nx.DiGraph,
    vocabulary: list[dict[str, Any]],
    uncovered_edges: set[tuple[str, str, str]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    for motif in vocabulary:
        matches = find_motif_matches(subgraph, motif, uncovered_edges=uncovered_edges, limit=1)
        if matches:
            return motif, matches[0]
    return None


def direct_match_best(
    subgraph: nx.DiGraph,
    vocab_index: dict[tuple[Any, ...], dict[str, Any]],
    uncovered_edges: set[tuple[str, str, str]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    best: tuple[dict[str, Any], dict[str, Any]] | None = None

    def consider(signature: tuple[Any, ...], nodes_placed: dict[str, str], edges: list[tuple[str, str, str]]) -> None:
        nonlocal best
        if best is not None:
            return
        motif = vocab_index.get(signature)
        if not motif:
            return
        if not all(edge in uncovered_edges for edge in edges):
            return
        best = (
            motif,
            {
                "nodes_placed": nodes_placed,
                "edges_placed": [list(edge) for edge in edges],
            },
        )

    for source, rel_type, target in list(uncovered_edges):
        source_tag = subgraph.nodes[source].get("semantic_tag", "unknown")
        target_tag = subgraph.nodes[target].get("semantic_tag", "unknown")
        consider(
            ("edge", source_tag, rel_type, target_tag),
            {"A": source, "B": target},
            [(source, rel_type, target)],
        )
        if best is not None:
            return best

        for next_node in subgraph.successors(target):
            if next_node == source:
                continue
            rel_2 = subgraph.edges[target, next_node].get("rel_type", "UNKNOWN")
            edge_2 = edge_key(target, rel_2, next_node)
            if edge_2 not in uncovered_edges:
                continue
            consider(
                (
                    "path",
                    source_tag,
                    rel_type,
                    target_tag,
                    rel_2,
                    subgraph.nodes[next_node].get("semantic_tag", "unknown"),
                ),
                {"A": source, "B": target, "C": next_node},
                [(source, rel_type, target), edge_2],
            )
            if best is not None:
                return best

        center = target
        center_tag = target_tag
        arm_1 = ("in", rel_type, source_tag, source, (source, rel_type, target))
        for pred in subgraph.predecessors(center):
            if pred == source:
                continue
            rel_2 = subgraph.edges[pred, center].get("rel_type", "UNKNOWN")
            edge_2 = edge_key(pred, rel_2, center)
            if edge_2 not in uncovered_edges:
                continue
            arm_2 = ("in", rel_2, subgraph.nodes[pred].get("semantic_tag", "unknown"), pred, edge_2)
            arms = sorted([arm_1, arm_2], key=lambda arm: arm[:3])
            consider(
                ("star", center_tag, *arms[0][:3], *arms[1][:3]),
                {"A": center, "B": arms[0][3], "C": arms[1][3]},
                [arms[0][4], arms[1][4]],
            )
            if best is not None:
                return best

        for succ in subgraph.successors(center):
            if succ == source:
                continue
            rel_2 = subgraph.edges[center, succ].get("rel_type", "UNKNOWN")
            edge_2 = edge_key(center, rel_2, succ)
            if edge_2 not in uncovered_edges:
                continue
            arm_2 = ("out", rel_2, subgraph.nodes[succ].get("semantic_tag", "unknown"), succ, edge_2)
            arms = sorted([arm_1, arm_2], key=lambda arm: arm[:3])
            consider(
                ("star", center_tag, *arms[0][:3], *arms[1][:3]),
                {"A": center, "B": arms[0][3], "C": arms[1][3]},
                [arms[0][4], arms[1][4]],
            )
            if best is not None:
                return best
    return None


def decompose_ego_graph(
    graph: nx.DiGraph,
    center: str,
    vocabulary: list[dict[str, Any]],
    radius: int = 2,
    max_ego_nodes: int = 60,
) -> dict[str, Any] | None:
    subgraph = ego_subgraph(graph, center, radius, max_ego_nodes)
    if subgraph is None or subgraph.number_of_edges() == 0:
        return None
    uncovered = graph_edge_keys(subgraph)
    placed_nodes: set[str] = set()
    sequence = []
    vocab_index = build_vocabulary_index(vocabulary)

    while uncovered:
        best = direct_match_best(subgraph, vocab_index, uncovered)
        if best is None and len(uncovered) < 10:
            best = match_best_motif(subgraph, vocabulary, uncovered)
        if best is None:
            break
        motif, match = best
        edges_placed = [tuple(edge) for edge in match["edges_placed"]]
        anchor = None
        for role_node in match["nodes_placed"].values():
            if role_node in placed_nodes:
                anchor = role_node
                break
        sequence.append(
            {
                "step": len(sequence),
                "motif_id": motif["motif_id"],
                "anchor_sctid": anchor,
                "nodes_placed": match["nodes_placed"],
                "edges_placed": [list(edge) for edge in edges_placed],
            }
        )
        placed_nodes.update(match["nodes_placed"].values())
        for edge in edges_placed:
            uncovered.discard(edge)

    covered_edges = subgraph.number_of_edges() - len(uncovered)
    coverage = covered_edges / subgraph.number_of_edges() if subgraph.number_of_edges() else 0.0
    return {
        "center_sctid": center,
        "center_term": graph.nodes[center].get("preferred_term", ""),
        "center_semantic_tag": graph.nodes[center].get("semantic_tag", "unknown"),
        "ego_graph_edges": subgraph.number_of_edges(),
        "covered_edges": covered_edges,
        "coverage": coverage,
        "sequence": sequence,
    }


def generate_assemblies(
    graph: nx.DiGraph,
    vocabulary: list[dict[str, Any]],
    min_center_degree: int = 3,
    radius: int = 2,
    max_ego_nodes: int = 60,
    max_assemblies: int = 50000,
    min_coverage: float = 0.0,
    seed: int = 42,
    node_list: list | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    if node_list is not None:
        centers = list(node_list)
    else:
        centers = [node for node in graph.nodes if graph.degree(node) >= min_center_degree]
        rng.shuffle(centers)
    assemblies = []
    ranked_vocab = sorted(
        vocabulary,
        key=lambda motif: (-motif.get("informativeness_score", 0.0), -motif.get("frequency", 0), motif["motif_id"]),
    )
    for index, center in enumerate(centers):
        if len(assemblies) >= max_assemblies:
            break
        assembly = decompose_ego_graph(graph, center, ranked_vocab, radius, max_ego_nodes)
        if assembly and assembly["sequence"] and assembly["coverage"] >= min_coverage:
            assemblies.append(assembly)
        if index and index % 5000 == 0:
            log_json("PROGRESS", "assemble", "generate", "Centers scanned", scanned=index, assemblies=len(assemblies))
    return assemblies


def split_assemblies(
    assemblies: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    shuffled = list(assemblies)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    train_end = int(n * 0.70)
    val_end = train_end + int(n * 0.15)
    return shuffled[:train_end], shuffled[train_end:val_end], shuffled[val_end:]


def assembly_stats(assemblies: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [len(item["sequence"]) for item in assemblies]
    coverages = [item["coverage"] for item in assemblies]
    unique_motifs = {
        step["motif_id"]
        for item in assemblies
        for step in item["sequence"]
    }
    return {
        "total_assemblies": len(assemblies),
        "mean_sequence_length": mean(lengths) if lengths else 0.0,
        "mean_coverage": mean(coverages) if coverages else 0.0,
        "assemblies_with_coverage_above_0.5": sum(1 for value in coverages if value > 0.5),
        "max_sequence_length": max(lengths) if lengths else 0,
        "unique_motifs_used": len(unique_motifs),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--graph")
    parser.add_argument("--vocabulary")
    parser.add_argument("--output")
    parser.add_argument("--stats-output")
    parser.add_argument("--max-assemblies", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    graph = load_graph(args.graph or config["data"]["graph_path"])
    vocabulary = json.loads(Path(args.vocabulary or config["data"]["motif_vocabulary_path"]).read_text())
    max_assemblies = args.max_assemblies or int(config["assembly"]["max_assemblies"])
    assemblies = generate_assemblies(
        graph,
        vocabulary,
        min_center_degree=int(config["assembly"]["min_center_degree"]),
        radius=int(config["assembly"]["ego_radius"]),
        max_ego_nodes=int(config["assembly"]["max_ego_nodes"]),
        max_assemblies=max_assemblies,
        min_coverage=float(config["assembly"]["min_coverage"]),
        seed=int(config["assembly"]["random_seed"]),
    )
    train, val, test = split_assemblies(assemblies, seed=int(config["assembly"]["random_seed"]))
    stats = assembly_stats(assemblies)
    stats.update({"train": len(train), "val": len(val), "test": len(test)})
    write_json(args.output or config["data"]["assemblies_path"], assemblies)
    write_json(args.stats_output or config["data"]["assembly_stats_path"], stats)
    write_json(config["data"]["assemblies_train_path"], train)
    write_json(config["data"]["assemblies_val_path"], val)
    write_json(config["data"]["assemblies_test_path"], test)
    log_json(
        "RESULT",
        "assemble",
        "generate",
        "Assemblies generated",
        total=stats["total_assemblies"],
        mean_len=stats["mean_sequence_length"],
        mean_coverage=stats["mean_coverage"],
        train=len(train),
        val=len(val),
        test=len(test),
    )
    print(f"Assemblies: {len(assemblies):,} train={len(train):,} val={len(val):,} test={len(test):,}")


if __name__ == "__main__":
    main()
