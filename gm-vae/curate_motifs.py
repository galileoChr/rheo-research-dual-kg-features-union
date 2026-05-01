"""Curate raw SNOMED motifs into a Phase 1 motif vocabulary."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import load_config, load_graph, log_json, write_json  # noqa: E402
from motif_matching import is_pure_isa_motif, motif_edge_types, motif_max_example_degree  # noqa: E402


def load_significance(path: str | Path) -> dict[str, dict[str, Any]]:
    candidate = Path(path)
    if not candidate.exists():
        return {}
    rows = json.loads(candidate.read_text())
    return {row["motif_id"]: row for row in rows}


def informativeness_score(motif: dict[str, Any], max_degree: int) -> float:
    distinct_edge_types = len(motif_edge_types(motif))
    return float(motif["frequency"]) * distinct_edge_types / max(1, max_degree)


def curate_motifs(
    graph: Any,
    motifs: list[dict[str, Any]],
    significance_by_id: dict[str, dict[str, Any]],
    hub_degree_threshold: int = 1000,
    keep_pure_isa: int = 20,
    target_min_motifs: int = 500,
    target_max_motifs: int = 1500,
    max_examples: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    enriched = []
    for motif in motifs:
        max_degree = motif_max_example_degree(graph, motif)
        sig = significance_by_id.get(motif["motif_id"], {})
        item = {
            **motif,
            "examples": motif.get("examples", [])[:max_examples],
            "z_score": sig.get("z_score"),
            "random_mean": sig.get("random_mean"),
            "random_std": sig.get("random_std"),
            "pure_isa": is_pure_isa_motif(motif),
            "max_node_degree_in_graph": max_degree,
        }
        item["informativeness_score"] = informativeness_score(item, max_degree)
        enriched.append(item)

    pure_isa = sorted(
        [motif for motif in enriched if motif["pure_isa"]],
        key=lambda motif: (-motif["frequency"], motif["motif_id"]),
    )
    non_hierarchy = [motif for motif in enriched if not motif["pure_isa"]]
    hierarchy_kept = pure_isa[:keep_pure_isa]
    after_hierarchy = non_hierarchy + hierarchy_kept

    non_hub = [
        motif
        for motif in after_hierarchy
        if motif["pure_isa"] or motif["max_node_degree_in_graph"] <= hub_degree_threshold
    ]
    ranked = sorted(
        non_hub,
        key=lambda motif: (-motif["informativeness_score"], -motif["frequency"], motif["motif_id"]),
    )

    if len(ranked) > target_max_motifs:
        vocabulary = ranked[:target_max_motifs]
    else:
        vocabulary = ranked
    if len(vocabulary) < target_min_motifs:
        fallback = [
            motif
            for motif in sorted(
                after_hierarchy,
                key=lambda motif: (-motif["informativeness_score"], -motif["frequency"], motif["motif_id"]),
            )
            if motif["motif_id"] not in {item["motif_id"] for item in vocabulary}
        ]
        vocabulary.extend(fallback[: target_min_motifs - len(vocabulary)])

    vocabulary = [
        {
            "motif_id": motif["motif_id"],
            "size": motif["size"],
            "pattern": motif["pattern"],
            "frequency": motif["frequency"],
            "informativeness_score": motif["informativeness_score"],
            "z_score": motif["z_score"],
            "pure_isa": motif["pure_isa"],
            "max_node_degree_in_graph": motif["max_node_degree_in_graph"],
            "examples": motif.get("examples", [])[:max_examples],
        }
        for motif in vocabulary
    ]

    frequencies = [motif["frequency"] for motif in vocabulary]
    edge_types = sorted({edge for motif in vocabulary for edge in motif_edge_types(motif)})
    stats = {
        "raw_motifs": len(motifs),
        "after_hierarchy_filter": len(after_hierarchy),
        "after_hub_filter": len(non_hub),
        "final_vocabulary_size": len(vocabulary),
        "edge_types_represented": edge_types,
        "mean_frequency": statistics.mean(frequencies) if frequencies else 0.0,
        "median_frequency": statistics.median(frequencies) if frequencies else 0.0,
        "hub_degree_threshold": hub_degree_threshold,
        "pure_isa_kept": sum(1 for motif in vocabulary if motif["pure_isa"]),
    }
    return vocabulary, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--graph")
    parser.add_argument("--motifs")
    parser.add_argument("--significance")
    parser.add_argument("--output")
    parser.add_argument("--stats-output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    graph_path = args.graph or config["data"]["graph_path"]
    motifs_path = args.motifs or config["data"]["motifs_path"]
    significance_path = args.significance or config["data"]["motif_significance_path"]
    output_path = args.output or config["data"]["motif_vocabulary_path"]
    stats_path = args.stats_output or config["data"]["vocab_stats_path"]

    graph = load_graph(graph_path)
    motifs = json.loads(Path(motifs_path).read_text())
    significance = load_significance(significance_path)
    vocabulary, stats = curate_motifs(
        graph,
        motifs,
        significance,
        hub_degree_threshold=int(config["curation"]["hub_degree_threshold"]),
        keep_pure_isa=int(config["curation"]["keep_pure_isa"]),
        target_min_motifs=int(config["curation"]["target_min_motifs"]),
        target_max_motifs=int(config["curation"]["target_max_motifs"]),
        max_examples=int(config["curation"]["max_examples_per_motif"]),
    )
    write_json(output_path, vocabulary)
    write_json(stats_path, stats)
    log_json(
        "RESULT",
        "curate",
        "vocabulary",
        "Motif vocabulary curated",
        raw=stats["raw_motifs"],
        after_hierarchy_filter=stats["after_hierarchy_filter"],
        after_hub_filter=stats["after_hub_filter"],
        final_vocab=stats["final_vocabulary_size"],
    )
    print(f"Final motif vocabulary: {stats['final_vocabulary_size']:,}")
    print(f"Edge types represented: {len(stats['edge_types_represented']):,}")


if __name__ == "__main__":
    main()
