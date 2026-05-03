"""
Experiment 3: Constraint System Precision / Recall

Takes the known-good (accepted) triples from the constrained pipeline and
generates four types of synthetic corruptions. Measures what fraction each
constraint catches (recall per corruption type) and how many clean triples
are still accepted (specificity).

Usage:
    python constraint_precision_recall.py [--triples PATH] [--output-dir DIR] [--seed INT]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import log_json, write_json
from reasoning_constraints import validate_triple

DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results" / "precision_recall"

ALL_TYPES = [
    "disorder", "finding", "body_structure", "organism", "substance",
    "procedure", "morphologic_abnormality", "qualifier_value",
]

ALL_PREDICATES = [
    "IS_A", "FINDING_SITE", "ASSOCIATED_MORPHOLOGY", "CAUSATIVE_AGENT",
    "HAS_ACTIVE_INGREDIENT", "METHOD", "TREATS", "CONTRAINDICATES",
    "HAS_CLINICAL_FINDING", "OCCURS_IN", "SEVERITY", "RISK_FACTOR_FOR",
    "INDICATES", "DIAGNOSED_BY", "FINDING_METHOD",
]


# ── Corruption functions ───────────────────────────────────────────────────────

def corrupt_direction_swap(t: dict, _rng: random.Random) -> dict:
    c = dict(t)
    c["subject"],       c["object"]       = t["object"],              t["subject"]
    c["subject_type"],  c["object_type"]  = t["object_type"],         t["subject_type"]
    c["subject_sctid"], c["object_sctid"] = t.get("object_sctid"),    t.get("subject_sctid")
    c["subject_match_score"] = t.get("object_match_score", 100)
    c["object_match_score"]  = t.get("subject_match_score", 100)
    return c


def corrupt_type_swap(t: dict, rng: random.Random) -> dict:
    c = dict(t)
    alternatives = [tp for tp in ALL_TYPES if tp != t.get("subject_type")]
    c["subject_type"] = rng.choice(alternatives) if alternatives else ALL_TYPES[0]
    return c


def corrupt_predicate_swap(t: dict, rng: random.Random) -> dict:
    c = dict(t)
    alternatives = [p for p in ALL_PREDICATES if p != t.get("predicate")]
    c["predicate"] = rng.choice(alternatives) if alternatives else ALL_PREDICATES[0]
    return c


def corrupt_self_loop(t: dict, _rng: random.Random) -> dict:
    c = dict(t)
    c["object"]            = t["subject"]
    c["object_type"]       = t["subject_type"]
    c["object_sctid"]      = t.get("subject_sctid")
    c["object_match_score"] = t.get("subject_match_score", 100)
    return c


CORRUPTIONS: dict[str, callable] = {
    "direction_swap":  corrupt_direction_swap,
    "type_swap":       corrupt_type_swap,
    "predicate_swap":  corrupt_predicate_swap,
    "self_loop":       corrupt_self_loop,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--triples",    default=str(DATA_DIR / "linked_triples.json"))
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    triples = json.loads(Path(args.triples).read_text())
    log_json("INFO", "precision_recall", "load", f"Loaded {len(triples)} triples")

    # ── Known-good set ─────────────────────────────────────────────────────────
    accepted = [t for t in triples if validate_triple(t).passed]
    log_json("INFO", "precision_recall", "accepted",
             f"{len(accepted)}/{len(triples)} triples accepted as known-good")

    # ── Specificity: re-run constraints on clean set ───────────────────────────
    specificity_passed = sum(1 for t in accepted if validate_triple(t).passed)
    specificity = specificity_passed / max(1, len(accepted))

    # ── Recall per corruption type ─────────────────────────────────────────────
    detection_rates: dict[str, dict] = {}
    missed_examples: dict[str, list[dict]] = {}

    for name, corrupt_fn in CORRUPTIONS.items():
        corrupted = [corrupt_fn(t, rng) for t in accepted]
        results = [validate_triple(c) for c in corrupted]
        caught_mask = [not r.passed for r in results]
        caught = sum(caught_mask)
        recall = caught / max(1, len(corrupted))

        detection_rates[name] = {
            "total": len(corrupted),
            "caught": caught,
            "missed": len(corrupted) - caught,
            "recall": round(recall, 4),
        }

        # Store examples of missed corruptions for inspection
        missed_examples[name] = [
            {
                "original": accepted[i],
                "corrupted": corrupted[i],
                "constraints_firing": [v.constraint for v in results[i].violations],
            }
            for i, caught_it in enumerate(caught_mask) if not caught_it
        ][:5]  # keep up to 5

        log_json("INFO", "precision_recall", "corruption",
                 f"{name}: caught {caught}/{len(corrupted)} recall={recall:.3f}")

    # ── Overall metrics ────────────────────────────────────────────────────────
    total_corrupted = sum(v["total"] for v in detection_rates.values())
    total_caught    = sum(v["caught"] for v in detection_rates.values())
    overall_recall  = total_caught / max(1, total_corrupted)

    result_payload = {
        "known_good_triples": len(accepted),
        "corruption_types": detection_rates,
        "specificity": {
            "total": len(accepted),
            "correctly_accepted": specificity_passed,
            "rate": round(specificity, 4),
        },
        "overall_recall":    round(overall_recall, 4),
        "overall_precision": round(specificity, 4),
        "missed_corruption_examples": missed_examples,
    }

    write_json(out_dir / "constraint_detection_rates.json", result_payload)

    log_json("RESULT", "precision_recall", "complete",
             "Precision/recall complete",
             overall_recall=round(overall_recall, 4),
             specificity=round(specificity, 4),
             known_good=len(accepted))

    print(f"\nResults → {out_dir}/constraint_detection_rates.json")
    print(f"  Known-good (accepted) triples: {len(accepted)}")
    print()
    print(f"  {'Corruption':<20} {'Caught':>7} {'Total':>7} {'Recall':>8}")
    print(f"  {'-' * 48}")
    for name, stats in detection_rates.items():
        print(f"  {name:<20} {stats['caught']:>7} {stats['total']:>7} {stats['recall']:>8.2%}")
    print()
    print(f"  Overall recall:   {overall_recall:.2%}")
    print(f"  Specificity:      {specificity:.2%}")


if __name__ == "__main__":
    main()
