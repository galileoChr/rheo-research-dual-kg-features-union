"""
Extract 1000 active SNOMED concepts with relationships directly from RF2 files.
No database needed.

Output CSV columns: sctid, preferred_term, semantic_tag, parents, finding_site,
                    assoc_morphology, causative_agent

parents / finding_site / etc. are pipe-separated (|) when multiple values.

Usage:
  python scripts/extract_snomed_enriched.py --output oc-lrt/snomed_1k.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(10_000_000)

BASE = Path("SNOMED-CT/SnomedCT_InternationalRF2_PRODUCTION_20260401T120000Z/Snapshot/Terminology")
LANG_BASE = Path("SNOMED-CT/SnomedCT_InternationalRF2_PRODUCTION_20260401T120000Z/Snapshot/Refset/Language")

CONCEPTS_FILE    = BASE / "sct2_Concept_Snapshot_INT_20260401.txt"
DESCRIPTIONS_FILE= BASE / "sct2_Description_Snapshot-en_INT_20260401.txt"
RELS_FILE        = BASE / "sct2_Relationship_Snapshot_INT_20260401.txt"
LANG_FILE        = LANG_BASE / "der2_cRefset_LanguageSnapshot-en_INT_20260401.txt"

# SNOMED relationship type SCTIDs
IS_A              = "116680003"
FINDING_SITE      = "363698007"
ASSOC_MORPHOLOGY  = "116676008"
CAUSATIVE_AGENT   = "246075003"

# Description type SCTIDs
FSN_TYPE          = "900000000000003001"
SYNONYM_TYPE      = "900000000000013009"

# Language refset acceptability
PREFERRED         = "900000000000548007"


def load_preferred_terms(desc_file: Path, lang_file: Path) -> dict[str, str]:
    """Returns conceptId -> preferred synonym (PT), falling back to FSN."""
    # Load acceptability for all description IDs
    preferred_desc_ids: set[str] = set()
    with open(lang_file, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["active"] == "1" and row["acceptabilityId"] == PREFERRED:
                preferred_desc_ids.add(row["referencedComponentId"])

    fsn: dict[str, str] = {}
    pt: dict[str, str] = {}
    with open(desc_file, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["active"] != "1":
                continue
            cid = row["conceptId"]
            if row["typeId"] == FSN_TYPE:
                fsn[cid] = row["term"]
            elif row["typeId"] == SYNONYM_TYPE and row["id"] in preferred_desc_ids:
                pt[cid] = row["term"]

    # Merge: prefer PT, fall back to FSN
    result = {**fsn, **pt}
    return result


def extract_semantic_tag(fsn_term: str) -> str:
    """Extract tag from 'Pneumonia (disorder)' -> 'disorder'."""
    if "(" in fsn_term and fsn_term.endswith(")"):
        return fsn_term[fsn_term.rfind("(") + 1:-1]
    return ""


def load_active_concepts(concepts_file: Path) -> list[str]:
    sctids = []
    with open(concepts_file, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["active"] == "1":
                sctids.append(row["id"])
    return sctids


def load_relationships(rels_file: Path) -> dict[str, dict[str, list[str]]]:
    """Returns {sourceId: {typeId: [destinationId, ...]}}"""
    rels: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    with open(rels_file, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["active"] != "1":
                continue
            rels[row["sourceId"]][row["typeId"]].append(row["destinationId"])
    return rels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()

    print("Loading preferred terms...", flush=True)
    preferred = load_preferred_terms(DESCRIPTIONS_FILE, LANG_FILE)

    # Load FSNs separately for semantic tag extraction
    fsn_map: dict[str, str] = {}
    with open(DESCRIPTIONS_FILE, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["active"] == "1" and row["typeId"] == FSN_TYPE:
                fsn_map[row["conceptId"]] = row["term"]

    print("Loading relationships...", flush=True)
    rels = load_relationships(RELS_FILE)

    print("Loading active concepts...", flush=True)
    all_active = load_active_concepts(CONCEPTS_FILE)
    print(f"  {len(all_active)} active concepts found", flush=True)

    rows = []
    for sctid in all_active:
        if len(rows) >= args.limit:
            break

        term = preferred.get(sctid, "")
        if not term:
            continue

        fsn_term = fsn_map.get(sctid, term)
        semantic_tag = extract_semantic_tag(fsn_term)

        concept_rels = rels.get(sctid, {})

        def resolve(type_id: str) -> str:
            dest_ids = concept_rels.get(type_id, [])
            names = [preferred.get(d, d) for d in dest_ids]
            return "|".join(names)

        rows.append({
            "sctid": sctid,
            "preferred_term": term,
            "semantic_tag": semantic_tag,
            "parents": resolve(IS_A),
            "finding_site": resolve(FINDING_SITE),
            "assoc_morphology": resolve(ASSOC_MORPHOLOGY),
            "causative_agent": resolve(CAUSATIVE_AGENT),
        })

    print(f"Writing {len(rows)} concepts to {args.output}...", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sctid", "preferred_term", "semantic_tag", "parents", "finding_site", "assoc_morphology", "causative_agent"])
        writer.writeheader()
        writer.writerows(rows)

    # Quick stats
    from collections import Counter
    tags = Counter(r["semantic_tag"] for r in rows)
    no_rels = sum(1 for r in rows if not r["parents"] and not r["finding_site"] and not r["assoc_morphology"])
    print(f"\nDone. Top semantic tags:")
    for tag, count in tags.most_common(8):
        print(f"  {tag or '(none)'}: {count}")
    print(f"Concepts with zero relationships: {no_rels}")


if __name__ == "__main__":
    main()
