"""Build patient-fact prediction context and ground it in document-logic chains."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from logic_from_text.patient import explain_patient_prediction


def load_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, help="Directory containing frames.json and logic_chains.json")
    parser.add_argument("--patient", required=True, help="Patient vignette text")
    parser.add_argument("--question", help="Optional prediction question")
    parser.add_argument("--output", help="Optional path for patient grounding JSON")
    parser.add_argument("--top-k-chains", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    frames = load_json(results_dir / "frames.json")
    chains = load_json(results_dir / "logic_chains.json")
    result = explain_patient_prediction(
        args.patient,
        frames,
        chains,
        question=args.question,
        top_k_chains=args.top_k_chains,
    )
    if args.output:
        write_json(Path(args.output), result)

    print(
        json.dumps(
            {
                "patient_facts": [
                    {
                        "fact_id": fact["fact_id"],
                        "kind": fact["kind"],
                        "value": fact["value"],
                        "polarity": fact["polarity"],
                    }
                    for fact in result["patient_facts"]
                ],
                "prediction_context": result["prediction_context"],
                "contract_status": result["prediction_explanation_contract"]["status"],
                "supporting_chains": [
                    {
                        "chain_id": chain["chain_id"],
                        "chain_type": chain["chain_type"],
                        "score": chain["score"],
                        "roles": chain["roles"],
                        "shared_anchors": chain["shared_anchors"],
                    }
                    for chain in result["chain_grounding"]["supporting_chains"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
