"""Run the non-LLM document logic graph pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from logic_from_text.chains import find_logic_chains
from logic_from_text.frames import extract_frames, frames_to_json, load_passages
from logic_from_text.graph import build_logic_graph


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def summarize(frames: list[dict], graph: dict, chains: list[dict]) -> dict:
    return {
        "frames": len(frames),
        "edges": len(graph["edges"]),
        "chains": len(chains),
        "roles": dict(Counter(frame["role"] for frame in frames)),
        "edge_types": dict(Counter(edge["type"] for edge in graph["edges"])),
        "chain_types": dict(Counter(chain["chain_type"] for chain in chains)),
        "top_chains": chains[:10],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Passage JSON file")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--max-chains", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    frame_objs = extract_frames(load_passages(args.input))
    frames = frames_to_json(frame_objs)
    graph = build_logic_graph(frames)
    chains = find_logic_chains(graph, max_depth=args.max_depth, max_chains=args.max_chains)
    summary = summarize(frames, graph, chains)

    write_json(output_dir / "frames.json", frames)
    write_json(output_dir / "logic_graph.json", graph)
    write_json(output_dir / "logic_chains.json", chains)
    write_json(output_dir / "logic_summary.json", summary)

    print(json.dumps({key: summary[key] for key in ["frames", "edges", "chains", "roles", "chain_types"]}, indent=2))


if __name__ == "__main__":
    main()
