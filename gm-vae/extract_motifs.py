"""Enumerate frequent 2-node and 3-node SNOMED motif patterns."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import load_config, load_graph, log_json, write_json  # noqa: E402


def node_payload(graph: nx.DiGraph, node_id: str) -> dict[str, str]:
    data = graph.nodes[node_id]
    return {
        "sctid": str(node_id),
        "term": data.get("preferred_term", ""),
        "semantic_tag": data.get("semantic_tag", "unknown"),
    }


def edge_type(graph: nx.DiGraph, source: str, target: str) -> str | None:
    if not graph.has_edge(source, target):
        return None
    return graph.edges[source, target].get("rel_type", "UNKNOWN")


def add_example(
    examples: dict[tuple[Any, ...], list[dict[str, Any]]],
    key: tuple[Any, ...],
    example: dict[str, Any],
    max_examples: int,
) -> None:
    bucket = examples[key]
    if len(bucket) < max_examples:
        bucket.append(example)


def enumerate_size2(
    graph: nx.DiGraph,
    examples: dict[tuple[Any, ...], list[dict[str, Any]]],
    max_examples: int,
) -> Counter:
    counts: Counter = Counter()
    for source, target, data in graph.edges(data=True):
        source_tag = graph.nodes[source].get("semantic_tag", "unknown")
        target_tag = graph.nodes[target].get("semantic_tag", "unknown")
        rel_type = data.get("rel_type", "UNKNOWN")
        key = ("edge", source_tag, rel_type, target_tag)
        counts[key] += 1
        add_example(
            examples,
            key,
            {"A": node_payload(graph, source), "B": node_payload(graph, target)},
            max_examples,
        )
    return counts


def enumerate_size3(
    graph: nx.DiGraph,
    examples: dict[tuple[Any, ...], list[dict[str, Any]]],
    max_examples: int,
) -> Counter:
    counts: Counter = Counter()
    undirected = graph.to_undirected(as_view=True)

    for center in graph.nodes:
        center_tag = graph.nodes[center].get("semantic_tag", "unknown")
        arm_groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        for neighbor in undirected.neighbors(center):
            rel = edge_type(graph, center, neighbor)
            direction = "out"
            if rel is None:
                rel = edge_type(graph, neighbor, center)
                direction = "in"
            if rel is None:
                continue
            tag = graph.nodes[neighbor].get("semantic_tag", "unknown")
            arm_groups[(direction, rel, tag)].append(neighbor)

        group_items = sorted(arm_groups.items())
        for (arm_1, nodes_1), (arm_2, nodes_2) in combinations(group_items, 2):
            arms = sorted([arm_1, arm_2])
            key = (
                "star",
                center_tag,
                arms[0][0],
                arms[0][1],
                arms[0][2],
                arms[1][0],
                arms[1][1],
                arms[1][2],
            )
            counts[key] += len(nodes_1) * len(nodes_2)
            if max_examples and len(examples[key]) < max_examples:
                first_nodes = nodes_1 if arm_1 == arms[0] else nodes_2
                second_nodes = nodes_2 if arm_1 == arms[0] else nodes_1
                add_example(
                    examples,
                    key,
                    {
                        "A": node_payload(graph, center),
                        "B": node_payload(graph, first_nodes[0]),
                        "C": node_payload(graph, second_nodes[0]),
                    },
                    max_examples,
                )

        for arm, nodes in group_items:
            if len(nodes) < 2:
                continue
            key = ("star", center_tag, arm[0], arm[1], arm[2], arm[0], arm[1], arm[2])
            counts[key] += len(nodes) * (len(nodes) - 1) // 2
            if max_examples and len(examples[key]) < max_examples:
                add_example(
                    examples,
                    key,
                    {
                        "A": node_payload(graph, center),
                        "B": node_payload(graph, nodes[0]),
                        "C": node_payload(graph, nodes[1]),
                    },
                    max_examples,
                )

    for b in graph.nodes:
        incoming: dict[tuple[str, str], list[str]] = defaultdict(list)
        outgoing: dict[tuple[str, str], list[str]] = defaultdict(list)
        for a in graph.predecessors(b):
            incoming[(graph.nodes[a].get("semantic_tag", "unknown"), edge_type(graph, a, b) or "UNKNOWN")].append(a)
        for c in graph.successors(b):
            outgoing[(edge_type(graph, b, c) or "UNKNOWN", graph.nodes[c].get("semantic_tag", "unknown"))].append(c)
        if not incoming or not outgoing:
            continue
        tag_b = graph.nodes[b].get("semantic_tag", "unknown")
        for (tag_a, rel_ab), nodes_a in incoming.items():
            for (rel_bc, tag_c), nodes_c in outgoing.items():
                overlap = set(nodes_a).intersection(nodes_c)
                frequency = len(nodes_a) * len(nodes_c) - len(overlap)
                if frequency <= 0:
                    continue
                key = (
                    "path",
                    tag_a,
                    rel_ab,
                    tag_b,
                    rel_bc,
                    tag_c,
                )
                counts[key] += frequency
                if max_examples and len(examples[key]) < max_examples:
                    example_added = False
                    for a in nodes_a[:5]:
                        for c in nodes_c[:5]:
                            if a == c:
                                continue
                            add_example(
                                examples,
                                key,
                                {
                                    "A": node_payload(graph, a),
                                    "B": node_payload(graph, b),
                                    "C": node_payload(graph, c),
                                },
                                max_examples,
                            )
                            example_added = True
                            break
                        if example_added:
                            break
    return counts


def motif_from_key(motif_id: str, key: tuple[Any, ...], frequency: int, examples: list[dict[str, Any]]) -> dict[str, Any]:
    kind = key[0]
    if kind == "edge":
        _, source_tag, rel_type, target_tag = key
        pattern = {
            "nodes": [
                {"role": "A", "semantic_tag": source_tag},
                {"role": "B", "semantic_tag": target_tag},
            ],
            "edges": [{"source": "A", "target": "B", "type": rel_type}],
        }
        size = 2
    elif kind == "path":
        _, tag_a, rel_ab, tag_b, rel_bc, tag_c = key
        pattern = {
            "nodes": [
                {"role": "A", "semantic_tag": tag_a},
                {"role": "B", "semantic_tag": tag_b},
                {"role": "C", "semantic_tag": tag_c},
            ],
            "edges": [
                {"source": "A", "target": "B", "type": rel_ab},
                {"source": "B", "target": "C", "type": rel_bc},
            ],
        }
        size = 3
    elif kind == "star":
        _, center_tag, dir_1, rel_1, tag_1, dir_2, rel_2, tag_2 = key
        edge_1 = {"source": "A", "target": "B", "type": rel_1} if dir_1 == "out" else {"source": "B", "target": "A", "type": rel_1}
        edge_2 = {"source": "A", "target": "C", "type": rel_2} if dir_2 == "out" else {"source": "C", "target": "A", "type": rel_2}
        pattern = {
            "nodes": [
                {"role": "A", "semantic_tag": center_tag},
                {"role": "B", "semantic_tag": tag_1},
                {"role": "C", "semantic_tag": tag_2},
            ],
            "edges": [edge_1, edge_2],
        }
        size = 3
    else:
        raise ValueError(f"Unknown motif key: {key}")
    return {
        "motif_id": motif_id,
        "size": size,
        "pattern": pattern,
        "frequency": frequency,
        "examples": examples,
    }


def motif_edges_signature(motif: dict[str, Any]) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        sorted(
            (edge["source"], edge["target"], edge["type"])
            for edge in motif["pattern"]["edges"]
        )
    )


def compute_coverage(graph: nx.DiGraph, motifs: list[dict[str, Any]]) -> float:
    frequent_edge_patterns = {
        (
            motif["pattern"]["nodes"][0]["semantic_tag"],
            motif["pattern"]["edges"][0]["type"],
            motif["pattern"]["nodes"][1]["semantic_tag"],
        )
        for motif in motifs
        if motif["size"] == 2
    }
    if graph.number_of_edges() == 0:
        return 0.0
    covered = 0
    for source, target, data in graph.edges(data=True):
        pattern = (
            graph.nodes[source].get("semantic_tag", "unknown"),
            data.get("rel_type", "UNKNOWN"),
            graph.nodes[target].get("semantic_tag", "unknown"),
        )
        if pattern in frequent_edge_patterns:
            covered += 1
    return covered / graph.number_of_edges()


def extract_motifs(graph: nx.DiGraph, min_support: int, max_motif_size: int, max_examples: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    examples: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    counts = enumerate_size2(graph, examples, max_examples)
    if max_motif_size >= 3:
        counts.update(enumerate_size3(graph, examples, max_examples))

    frequent = [(key, count) for key, count in counts.items() if count >= min_support]
    frequent.sort(key=lambda item: (-item[1], item[0]))
    motifs = [
        motif_from_key(f"m{index:03d}", key, count, examples[key])
        for index, (key, count) in enumerate(frequent, start=1)
    ]
    by_size = Counter(str(motif["size"]) for motif in motifs)
    edge_types = sorted({edge["type"] for motif in motifs for edge in motif["pattern"]["edges"]})
    coverage = compute_coverage(graph, motifs)
    summary = {
        "total_motifs_found": len(motifs),
        "by_size": dict(sorted(by_size.items())),
        "top_20_by_frequency": motifs[:20],
        "edge_types_in_motifs": edge_types,
        "coverage": coverage,
        "min_support": min_support,
        "max_motif_size": max_motif_size,
        "method": "enumeration",
    }
    return motifs, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--graph", help="Input graph path")
    parser.add_argument("--output", help="Motifs JSON output path")
    parser.add_argument("--summary-output", help="Motif summary output path")
    parser.add_argument("--min-support", type=int)
    parser.add_argument("--max-motif-size", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    graph_path = args.graph or config["data"]["graph_path"]
    motifs_path = args.output or config["data"]["motifs_path"]
    summary_path = args.summary_output or config["data"]["motif_summary_path"]
    min_support = args.min_support or int(config["motif_extraction"]["min_support"])
    max_motif_size = args.max_motif_size or int(config["motif_extraction"]["max_motif_size"])
    max_examples = int(config["motif_extraction"].get("max_examples_per_motif", 5))

    log_json("INFO", "motifs", "load", "Loading graph", graph_path=str(graph_path))
    graph = load_graph(graph_path)
    motifs, summary = extract_motifs(graph, min_support, max_motif_size, max_examples)
    write_json(motifs_path, motifs)
    write_json(summary_path, summary)
    log_json(
        "RESULT",
        "motifs",
        "extract",
        "Motifs extracted",
        total_motifs=len(motifs),
        size_2=summary["by_size"].get("2", 0),
        size_3=summary["by_size"].get("3", 0),
        min_support=min_support,
        coverage=summary["coverage"],
    )
    print(f"Total motifs found: {len(motifs):,}")
    print(f"By size: {summary['by_size']}")
    print(f"Coverage: {summary['coverage']:.3f}")
    print("Top 10 motifs:")
    for motif in motifs[:10]:
        edge_text = ", ".join(
            f"{edge['source']} -{edge['type']}-> {edge['target']}"
            for edge in motif["pattern"]["edges"]
        )
        print(f"  {motif['motif_id']} freq={motif['frequency']:,} size={motif['size']} {edge_text}")


if __name__ == "__main__":
    main()
