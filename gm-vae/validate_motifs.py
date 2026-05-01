"""Validate frequent motifs with human-readable reports and random baselines."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import networkx as nx

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_motifs import extract_motifs  # noqa: E402
from gm_vae_utils import load_config, load_graph, log_json, write_json  # noqa: E402


def motif_key(motif: dict[str, Any]) -> str:
    nodes = sorted((node["role"], node["semantic_tag"]) for node in motif["pattern"]["nodes"])
    edges = sorted((edge["source"], edge["target"], edge["type"]) for edge in motif["pattern"]["edges"])
    return json.dumps({"nodes": nodes, "edges": edges}, sort_keys=True)


def is_pure_isa(motif: dict[str, Any]) -> bool:
    return all(edge["type"] == "IS_A" for edge in motif["pattern"]["edges"])


def distinct_edge_type_count(motif: dict[str, Any]) -> int:
    return len({edge["type"] for edge in motif["pattern"]["edges"]})


def pattern_text(motif: dict[str, Any]) -> str:
    tags = {node["role"]: node["semantic_tag"] for node in motif["pattern"]["nodes"]}
    pieces = []
    for edge in motif["pattern"]["edges"]:
        pieces.append(
            f"{edge['source']}[{tags[edge['source']]}] --{edge['type']}--> "
            f"{edge['target']}[{tags[edge['target']]}]"
        )
    return " | ".join(pieces)


def make_randomized_graph(graph: nx.DiGraph, seed: int) -> nx.DiGraph:
    rng = random.Random(seed)
    nodes = list(graph.nodes())
    randomized = nx.DiGraph()
    randomized.add_nodes_from(graph.nodes(data=True))
    out_stubs = [source for source, _, _ in graph.edges(data=True)]
    in_stubs = [target for _, target, _ in graph.edges(data=True)]
    edge_attrs = [data.copy() for _, _, data in graph.edges(data=True)]
    rng.shuffle(in_stubs)
    rng.shuffle(edge_attrs)

    for source, target, attrs in zip(out_stubs, in_stubs, edge_attrs, strict=False):
        if source == target and len(nodes) > 1:
            target = rng.choice([node for node in nodes if node != source])
        if randomized.has_edge(source, target):
            continue
        randomized.add_edge(source, target, **attrs)
    return randomized


def compute_significance(
    graph: nx.DiGraph,
    motifs: list[dict[str, Any]],
    min_support: int,
    max_motif_size: int,
    n_random_graphs: int,
    seed: int,
) -> list[dict[str, Any]]:
    observed = {motif_key(motif): motif for motif in motifs}
    random_counts: dict[str, list[int]] = {key: [] for key in observed}

    for index in range(n_random_graphs):
        random_graph = make_randomized_graph(graph, seed + index)
        random_motifs, _ = extract_motifs(
            random_graph,
            min_support=1,
            max_motif_size=max_motif_size,
            max_examples=0,
        )
        random_freq_by_key = {motif_key(motif): motif["frequency"] for motif in random_motifs}
        for key in observed:
            random_counts[key].append(random_freq_by_key.get(key, 0))
        log_json(
            "PROGRESS",
            "motifs",
            "significance",
            "Random baseline graph scored",
            graph_index=index + 1,
            n_random_graphs=n_random_graphs,
        )

    scores = []
    for key, motif in observed.items():
        baseline = random_counts[key]
        baseline_mean = mean(baseline) if baseline else 0.0
        baseline_std = pstdev(baseline) if len(baseline) > 1 else 0.0
        if baseline_std == 0:
            z_score = math.inf if motif["frequency"] > baseline_mean else 0.0
        else:
            z_score = (motif["frequency"] - baseline_mean) / baseline_std
        scores.append(
            {
                "motif_id": motif["motif_id"],
                "frequency": motif["frequency"],
                "random_mean": baseline_mean,
                "random_std": baseline_std,
                "z_score": z_score,
                "significant": z_score > 3.0,
            }
        )
    return scores


def write_report(
    motifs: list[dict[str, Any]],
    significance: list[dict[str, Any]],
    output_path: str | Path,
    top_k: int,
    significance_threshold: float,
) -> dict[str, Any]:
    sig_by_id = {row["motif_id"]: row for row in significance}
    pure_isa_count = sum(1 for motif in motifs if is_pure_isa(motif))
    multi_relation_count = sum(1 for motif in motifs if distinct_edge_type_count(motif) > 1)
    significant_count = sum(
        1
        for row in significance
        if row.get("z_score") is not None and row["z_score"] > significance_threshold
    )

    lines = [
        "# GM-VAE Motif Validation Report",
        "",
        f"Total motifs: {len(motifs)}",
        f"Pure IS-A motifs: {pure_isa_count}",
        f"Multi-relation motifs: {multi_relation_count}",
        f"Significant motifs (z > {significance_threshold}): {significant_count}",
        "",
        "## Top Motifs",
        "",
    ]

    for motif in motifs[:top_k]:
        sig = sig_by_id.get(motif["motif_id"], {})
        lines.extend(
            [
                f"### {motif['motif_id']} | frequency={motif['frequency']} | "
                f"size={motif['size']} | distinct_edge_types={distinct_edge_type_count(motif)} | "
                f"pure_isa={is_pure_isa(motif)} | z={sig.get('z_score', 'NA')}",
                pattern_text(motif),
                "",
                "Examples:",
            ]
        )
        for example in motif.get("examples", [])[:5]:
            parts = [
                f"{role}: {payload.get('term', '')} [{payload.get('sctid', '')}]"
                for role, payload in sorted(example.items())
            ]
            lines.append("- " + " | ".join(parts))
        lines.append("")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    return {
        "pure_isa_count": pure_isa_count,
        "multi_relation_count": multi_relation_count,
        "significant_count": significant_count,
    }


def plot_frequency_vs_complexity(motifs: list[dict[str, Any]], output_path: str | Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log_json(
            "WARN",
            "motifs",
            "plot",
            "matplotlib not installed; skipping plot",
            output_path=str(output_path),
        )
        return

    x = [motif["frequency"] for motif in motifs]
    y = [distinct_edge_type_count(motif) for motif in motifs]
    colors = ["#b42318" if is_pure_isa(motif) else "#1f7a8c" for motif in motifs]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))
    plt.scatter(x, y, c=colors, alpha=0.75, edgecolors="none")
    plt.xscale("log")
    plt.xlabel("Motif frequency (log scale)")
    plt.ylabel("Number of distinct edge types")
    plt.title("SNOMED motif frequency vs relational complexity")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--graph", help="Input graph path")
    parser.add_argument("--motifs", help="Motifs JSON path")
    parser.add_argument("--report-output", help="Validation report output path")
    parser.add_argument("--significance-output", help="Significance JSON output path")
    parser.add_argument("--plot-output", help="Plot output path")
    parser.add_argument("--n-random-graphs", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--skip-significance", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    graph_path = args.graph or config["data"]["graph_path"]
    motifs_path = args.motifs or config["data"]["motifs_path"]
    report_path = args.report_output or config["data"]["motif_validation_path"]
    significance_path = args.significance_output or config["data"]["motif_significance_path"]
    plot_path = args.plot_output or config["figures"]["frequency_vs_complexity"]
    n_random_graphs = args.n_random_graphs
    if n_random_graphs is None:
        n_random_graphs = int(config["validation"]["n_random_graphs"])
    top_k = args.top_k or int(config["validation"]["top_k"])
    threshold = float(config["validation"]["significance_threshold"])
    min_support = int(config["motif_extraction"]["min_support"])
    max_motif_size = int(config["motif_extraction"]["max_motif_size"])
    seed = int(config["validation"].get("random_seed", 13))

    motifs = json.loads(Path(motifs_path).read_text())
    graph = load_graph(graph_path)
    if args.skip_significance or n_random_graphs == 0:
        significance = [
            {
                "motif_id": motif["motif_id"],
                "frequency": motif["frequency"],
                "random_mean": None,
                "random_std": None,
                "z_score": None,
                "significant": None,
            }
            for motif in motifs
        ]
    else:
        significance = compute_significance(
            graph,
            motifs,
            min_support=min_support,
            max_motif_size=max_motif_size,
            n_random_graphs=n_random_graphs,
            seed=seed,
        )
    write_json(significance_path, significance)
    report_stats = write_report(motifs, significance, report_path, top_k, threshold)
    plot_frequency_vs_complexity(motifs, plot_path)

    log_json(
        "RESULT",
        "motifs",
        "validate",
        "Motifs validated",
        pure_isa_count=report_stats["pure_isa_count"],
        multi_relation_count=report_stats["multi_relation_count"],
        significant_count=report_stats["significant_count"],
    )
    print(f"Validation report: {report_path}")
    print(f"Significance scores: {significance_path}")
    print(f"Plot: {plot_path}")
    print(f"Pure IS-A motifs: {report_stats['pure_isa_count']:,}")
    print(f"Multi-relation motifs: {report_stats['multi_relation_count']:,}")


if __name__ == "__main__":
    main()
