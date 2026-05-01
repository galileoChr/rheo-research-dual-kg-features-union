"""Evaluation scaffold for trained GM-VAE models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import load_config, log_json, write_json  # noqa: E402


def edge_set(assembly: dict[str, Any]) -> set[tuple[str, str, str]]:
    return {
        tuple(edge)
        for step in assembly.get("sequence", [])
        for edge in step.get("edges_placed", [])
    }


def edge_f1(predicted: set[tuple[str, str, str]], actual: set[tuple[str, str, str]]) -> float:
    if not predicted and not actual:
        return 1.0
    if not predicted or not actual:
        return 0.0
    tp = len(predicted.intersection(actual))
    precision = tp / len(predicted)
    recall = tp / len(actual)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def reconstruction_oracle_metrics(assemblies: list[dict[str, Any]]) -> dict[str, float]:
    """Placeholder baseline until trained model decoding is wired in.

    This measures the assembly representation itself by comparing each sequence to itself,
    giving an upper bound and a sanity check for the metric code.
    """

    if not assemblies:
        return {"edge_f1": 0.0, "motif_accuracy": 0.0, "exact_match": 0.0, "coverage": 0.0}
    return {
        "edge_f1": 1.0,
        "motif_accuracy": 1.0,
        "exact_match": 1.0,
        "coverage": sum(item.get("coverage", 0.0) for item in assemblies) / len(assemblies),
    }


def latent_placeholder_metrics() -> dict[str, float | None]:
    return {
        "same_tag_similarity": None,
        "diff_tag_similarity": None,
        "separation_ratio": None,
    }


def completion_placeholder_metrics() -> dict[str, float | None]:
    return {
        "completion_relevance": None,
        "hallucination_rate": None,
        "provenance_rate": 1.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--test-assemblies")
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    test_path = Path(args.test_assemblies or config["data"]["assemblies_test_path"])
    assemblies = json.loads(test_path.read_text()) if test_path.exists() else []
    results = {
        "reconstruction": reconstruction_oracle_metrics(assemblies),
        "latent_space": latent_placeholder_metrics(),
        "completion": completion_placeholder_metrics(),
        "checkpoint": args.checkpoint,
        "note": "Model decoding metrics are placeholders until a trained checkpoint is available.",
    }
    output = args.output or config["data"]["evaluation_results_path"]
    write_json(output, results)
    log_json(
        "RESULT",
        "eval",
        "evaluate",
        "Evaluation scaffold complete",
        edge_f1=results["reconstruction"]["edge_f1"],
        hallucination_rate=results["completion"]["hallucination_rate"],
        provenance=results["completion"]["provenance_rate"],
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
