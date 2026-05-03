"""
Experiment 1: Constraint Ablation Study

Partitions all extracted triples into accepted / rejected / warned, then
uses Gemini to validate each rejection and compute constraint precision.

Usage:
    python ablation_study.py [--triples PATH] [--linked PATH] [--output-dir DIR] [--env PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import log_json, write_json
from reasoning_constraints import PREDICATE_CONTRACTS, validate_triple

DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results" / "ablation"
MODEL = "gemini-2.5-flash"

VALIDATION_PROMPT = """\
Given this passage from a clinical guideline:
"{evidence}"

Which of these two statements more accurately represents the passage?

A: {subject} {predicate} {object}
B: {object} {predicate} {subject}

Answer ONLY "A" or "B".\
"""

RECLASSIFY_PROMPT = """\
Given this medical relationship extracted from a clinical guideline:
Subject: {subject} (type: {subject_type})
Object: {object} (type: {object_type})
Extracted predicate: {predicate}
Evidence: "{evidence}"

The predicate {predicate} is not valid between {subject_type} and {object_type}.

Which of these predicates best describes the relationship in the evidence?
{valid_predicates}

Answer with ONLY the predicate name, or "NONE" if no predicate fits.\
"""


def setup_gemini(env_path: str):
    if not os.environ.get("GEMINI_API_KEY"):
        env_file = Path(env_path)
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("GEMINI_API_KEY="):
                    os.environ["GEMINI_API_KEY"] = line.split("=", 1)[1].strip()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except ImportError:
        return None


def call_gemini(client, prompt: str, retries: int = 2) -> str:
    for attempt in range(retries + 1):
        try:
            time.sleep(1)
            resp = client.models.generate_content(model=MODEL, contents=prompt)
            return (resp.text or "").strip()
        except Exception as exc:
            if attempt == retries:
                log_json("WARN", "ablation", "gemini_error", str(exc))
                return ""
            time.sleep(2 ** attempt)
    return ""


def valid_predicates_for_pair(subject_type: str, object_type: str) -> list[str]:
    return sorted({pred for (s, pred, t) in PREDICATE_CONTRACTS
                   if s == subject_type and t == object_type})


def format_triple_block(idx: int, triple: dict, constraints: list[str],
                         verdict: str, llm_note: str) -> str:
    lines = [
        f"\nREJECTED TRIPLE #{idx + 1} [{', '.join(constraints)}]",
        f"  Subject:   {triple.get('subject')} ({triple.get('subject_type')})",
        f"  Predicate: {triple.get('predicate')}",
        f"  Object:    {triple.get('object')} ({triple.get('object_type')})",
        f"  Evidence:  \"{(triple.get('evidence') or '')[:150]}\"",
        f"  Verdict:   {verdict}",
    ]
    if llm_note:
        lines.append(f"  LLM:       {llm_note}")
    return "\n".join(lines)


def analyse_rejected(triple: dict, constraints: list[str], client,
                      breakdown: dict) -> tuple[str, str]:
    """
    Returns (verdict, llm_note) for one rejected triple.
    Updates breakdown in-place.
    """
    tp_constraints: list[str] = []
    fp_constraints: list[str] = []
    llm_parts: list[str] = []

    # ── Directional integrity ──
    if "directional_integrity" in constraints:
        breakdown["directional_integrity"]["count"] += 1
        if client:
            answer = call_gemini(client, VALIDATION_PROMPT.format(
                evidence=triple.get("evidence", ""),
                subject=triple.get("subject", ""),
                predicate=triple.get("predicate", ""),
                object=triple.get("object", ""),
            ))
            if answer.upper().startswith("B"):
                tp_constraints.append("directional_integrity")
                breakdown["directional_integrity"]["true_positives"] += 1
                llm_parts.append("directional: B (swapped matches → TRUE_POSITIVE)")
            elif answer.upper().startswith("A"):
                fp_constraints.append("directional_integrity")
                breakdown["directional_integrity"]["false_positives"] += 1
                llm_parts.append("directional: A (original matches → FALSE_POSITIVE)")
            else:
                breakdown["directional_integrity"]["uncertain"] += 1
                llm_parts.append(f"directional: uncertain ({answer[:30]})")
        else:
            breakdown["directional_integrity"]["llm_skipped"] += 1
            llm_parts.append("directional: LLM unavailable")

    # ── Type compatibility ──
    if "type_compatibility" in constraints:
        breakdown["type_compatibility"]["count"] += 1
        valid_preds = valid_predicates_for_pair(
            triple.get("subject_type", ""), triple.get("object_type", "")
        )
        if not valid_preds:
            # No valid predicate exists for this type pair at all
            tp_constraints.append("type_compatibility")
            breakdown["type_compatibility"]["true_positives"] += 1
            llm_parts.append("type_compat: no valid predicate for this type pair → TRUE_POSITIVE")
        elif client:
            answer = call_gemini(client, RECLASSIFY_PROMPT.format(
                subject=triple.get("subject", ""),
                subject_type=triple.get("subject_type", ""),
                object=triple.get("object", ""),
                object_type=triple.get("object_type", ""),
                predicate=triple.get("predicate", ""),
                evidence=triple.get("evidence", ""),
                valid_predicates=", ".join(valid_preds),
            )).upper()
            if answer and answer != "NONE" and answer in {p.upper() for p in valid_preds}:
                tp_constraints.append("type_compatibility")
                breakdown["type_compatibility"]["true_positives"] += 1
                breakdown["type_compatibility"]["reclassifiable"] += 1
                llm_parts.append(f"type_compat: reclassify → {answer} (TRUE_POSITIVE, fixable)")
            elif answer == "NONE":
                tp_constraints.append("type_compatibility")
                breakdown["type_compatibility"]["true_positives"] += 1
                llm_parts.append("type_compat: NONE — no valid predicate → TRUE_POSITIVE")
            else:
                fp_constraints.append("type_compatibility")
                breakdown["type_compatibility"]["false_positives"] += 1
                llm_parts.append(f"type_compat: unclear ({answer[:30]}) → FALSE_POSITIVE")
        else:
            breakdown["type_compatibility"]["llm_skipped"] += 1
            llm_parts.append("type_compat: LLM unavailable")

    # ── Clear-cut constraints (self_loop, evidence_grounding, link_quality) ──
    for c in constraints:
        if c not in ("directional_integrity", "type_compatibility"):
            breakdown[c]["count"] += 1
            breakdown[c]["true_positives"] += 1
            tp_constraints.append(c)
            llm_parts.append(f"{c}: auto TRUE_POSITIVE")

    if tp_constraints and not fp_constraints:
        verdict = "TRUE_POSITIVE"
    elif fp_constraints and not tp_constraints:
        verdict = "FALSE_POSITIVE"
    elif tp_constraints and fp_constraints:
        verdict = "MIXED"
    else:
        verdict = "UNCERTAIN"

    return verdict, " | ".join(llm_parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--triples", default=str(DATA_DIR / "extracted_triples.json"))
    parser.add_argument("--linked",  default=str(DATA_DIR / "linked_triples.json"))
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    parser.add_argument("--env", default="oc-lrt/.env")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    triples = json.loads(Path(args.linked).read_text())
    log_json("INFO", "ablation", "load", f"Loaded {len(triples)} linked triples")

    client = setup_gemini(args.env)
    if not client:
        log_json("WARN", "ablation", "gemini",
                 "Gemini unavailable — LLM validation skipped, all uncertain rejections marked UNCERTAIN")

    # ── Partition ──────────────────────────────────────────────────────────────
    accepted: list[dict] = []
    warned: list[dict] = []
    rejected_with_constraints: list[tuple[dict, list[str]]] = []

    for t in triples:
        result = validate_triple(t)
        if not result.passed:
            names = sorted({v.constraint for v in result.violations})
            rejected_with_constraints.append((t, names))
        elif result.warnings:
            warned.append(t)
        else:
            accepted.append(t)

    rejected = [t for t, _ in rejected_with_constraints]
    log_json("INFO", "ablation", "partition",
             f"accepted={len(accepted)} rejected={len(rejected)} warned={len(warned)}")

    # ── Validate each rejection ────────────────────────────────────────────────
    breakdown: dict[str, dict] = defaultdict(lambda: {
        "count": 0, "true_positives": 0, "false_positives": 0,
        "uncertain": 0, "reclassifiable": 0, "llm_skipped": 0,
    })
    analysis_blocks: list[str] = []

    for idx, (triple, constraints) in enumerate(rejected_with_constraints):
        verdict, llm_note = analyse_rejected(triple, constraints, client, breakdown)
        analysis_blocks.append(
            format_triple_block(idx, triple, constraints, verdict, llm_note)
        )
        log_json("INFO", "ablation", "triple",
                 f"Triple {idx + 1}/{len(rejected_with_constraints)}: {verdict}",
                 subject=triple.get("subject"), predicate=triple.get("predicate"),
                 object=triple.get("object"))

    # ── Precision ──────────────────────────────────────────────────────────────
    total_tp = sum(v["true_positives"] for v in breakdown.values())
    total_fp = sum(v["false_positives"] for v in breakdown.values())
    precision = total_tp / max(1, total_tp + total_fp)

    # ── Outputs ───────────────────────────────────────────────────────────────
    result_payload = {
        "total_triples": len(triples),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "warned": len(warned),
        "rejection_breakdown": {k: dict(v) for k, v in breakdown.items()},
        "constraint_precision": round(precision, 4),
        "constraint_recall_note": "cannot compute without exhaustive manual annotation of all triples",
    }
    write_json(out_dir / "ablation_results.json", result_payload)

    header = (
        f"CONSTRAINT ABLATION — REJECTED TRIPLE ANALYSIS\n"
        f"Total: {len(triples)} | Accepted: {len(accepted)} | "
        f"Rejected: {len(rejected)} | Warned: {len(warned)}\n"
        f"Constraint precision: {precision:.2%}\n"
        f"{'=' * 70}"
    )
    (out_dir / "rejected_triples_analysis.txt").write_text(
        header + "\n".join(analysis_blocks) + "\n"
    )

    log_json("RESULT", "ablation", "complete", "Ablation complete",
             accepted=len(accepted), rejected=len(rejected),
             precision=round(precision, 4))

    print(f"\nResults → {out_dir}/")
    print(f"  accepted={len(accepted)}  rejected={len(rejected)}  warned={len(warned)}")
    print(f"  precision={precision:.2%}  (tp={total_tp}, fp={total_fp})")
    for name, stats in breakdown.items():
        print(f"  [{name}] count={stats['count']} tp={stats['true_positives']} "
              f"fp={stats['false_positives']}")


if __name__ == "__main__":
    main()
