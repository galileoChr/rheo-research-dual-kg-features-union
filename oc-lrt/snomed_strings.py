"""
Task 1: Build structured and clinical embedding strings for SNOMED CT concepts.

Input CSV columns expected: sctid, preferred_term, semantic_tag,
  parents, finding_site, assoc_morphology, causative_agent (optional)

Usage:
  python snomed_strings.py --input snomed_1k.csv --output snomed_1k_strings.json
  python snomed_strings.py --input snomed_1k.csv --output snomed_1k_strings.json --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import utils.logging as log

MODULE = "strings"

csv.field_size_limit(10_000_000)


@dataclass
class ConceptRow:
    sctid: str
    preferred_term: str
    semantic_tag: str
    parents: list[str] = field(default_factory=list)
    finding_site: Optional[str] = None
    assoc_morphology: Optional[str] = None
    causative_agent: Optional[str] = None


def _parse_cell(value: str) -> Optional[str]:
    v = value.strip()
    return v if v and v.lower() not in ("null", "none", "") else None


def _parse_list(value: str) -> list[str]:
    if not value or value.strip().lower() in ("null", "none", ""):
        return []
    return [p.strip() for p in value.split("|") if p.strip()]


def load_csv(path: Path) -> list[ConceptRow]:
    rows: list[ConceptRow] = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            rows.append(ConceptRow(
                sctid=raw["sctid"].strip(),
                preferred_term=raw["preferred_term"].strip(),
                semantic_tag=raw["semantic_tag"].strip(),
                parents=_parse_list(raw.get("parents", "")),
                finding_site=_parse_cell(raw.get("finding_site", "")),
                assoc_morphology=_parse_cell(raw.get("assoc_morphology", "")),
                causative_agent=_parse_cell(raw.get("causative_agent", "")),
            ))
    return rows


def build_structured(c: ConceptRow) -> str:
    parts = [f"{c.preferred_term}."]
    if c.parents:
        parts.append(f"IS-A: {', '.join(c.parents)}.")
    if c.finding_site:
        parts.append(f"FINDING-SITE: {c.finding_site}.")
    if c.assoc_morphology:
        parts.append(f"ASSOCIATED-MORPHOLOGY: {c.assoc_morphology}.")
    if c.causative_agent:
        parts.append(f"CAUSATIVE-AGENT: {c.causative_agent}.")
    return " ".join(parts)


def build_clinical(c: ConceptRow) -> str:
    term = c.preferred_term.lower()
    sentence = f"The patient may have {term}"
    if c.parents:
        sentence += f", a type of {c.parents[0].lower()}"
    sentence += "."
    extras: list[str] = []
    if c.finding_site:
        extras.append(f"typically affecting the {c.finding_site.lower()}")
    if c.assoc_morphology:
        extras.append(f"characterized by {c.assoc_morphology.lower()}")
    if c.causative_agent:
        extras.append(f"caused by {c.causative_agent.lower()}")
    if extras:
        sentence += " " + ", ".join(extras).capitalize() + "."
    return sentence


def build_strings(rows: list[ConceptRow]) -> list[dict]:
    out = []
    for c in rows:
        out.append({
            "sctid": c.sctid,
            "preferred_term": c.preferred_term,
            "semantic_tag": c.semantic_tag,
            "string_structured": build_structured(c),
            "string_clinical": build_clinical(c),
            # Relations dict — keys match prompt_relations column names in clinical.yaml
            "relations": {
                "finding_site": c.finding_site,
                "assoc_morphology": c.assoc_morphology,
                "causative_agent": c.causative_agent,
                "parents": c.parents,
            },
        })
    return out


def print_stats(rows: list[ConceptRow], records: list[dict]) -> None:
    from collections import Counter
    tag_counts = Counter(r.semantic_tag for r in rows)
    zero_rel = [r.sctid for r in rows if not r.parents and not r.finding_site and not r.assoc_morphology and not r.causative_agent]

    avg_struct = sum(len(r["string_structured"]) for r in records) / len(records)
    avg_clin = sum(len(r["string_clinical"]) for r in records) / len(records)

    print("\n=== SNOMED String Stats ===")
    print(f"Total concepts: {len(rows)}")
    print(f"\nBy semantic_tag:")
    for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1]):
        print(f"  {tag}: {count}")
    print(f"\nAvg string length — structured: {avg_struct:.0f} chars | clinical: {avg_clin:.0f} chars")
    if zero_rel:
        print(f"\n[FLAG] {len(zero_rel)} concepts with ZERO relationships: {zero_rel[:10]}{'...' if len(zero_rel) > 10 else ''}")
    else:
        print("\nAll concepts have at least one relationship.")
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        log.error(MODULE, "load_csv", f"Input file not found: {args.input}")
        sys.exit(1)

    log.info(MODULE, "load_csv", f"Loading {args.input}")
    rows = load_csv(args.input)
    log.info(MODULE, "load_csv", f"Loaded {len(rows)} concepts")

    if args.dry_run:
        log.info(MODULE, "dry_run", "Dry run — validating input only, no output written")
        sample = build_strings(rows[:3])
        for s in sample:
            print(f"\n[{s['sctid']}] {s['preferred_term']}")
            print(f"  A: {s['string_structured']}")
            print(f"  B: {s['string_clinical']}")
        sys.exit(0)

    records = build_strings(rows)

    zero_rel_sctids = [r.sctid for r in rows if not r.parents and not r.finding_site and not r.assoc_morphology and not r.causative_agent]
    for sctid in zero_rel_sctids:
        log.warn(MODULE, "build_strings", f"Concept {sctid} has zero relationships")

    log.info(MODULE, "write_output", f"Writing {args.output}")
    args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    size_kb = args.output.stat().st_size / 1024
    log.info(MODULE, "write_output", f"Wrote {args.output}", path=str(args.output), size_kb=round(size_kb, 1))

    print_stats(rows, records)


if __name__ == "__main__":
    main()
