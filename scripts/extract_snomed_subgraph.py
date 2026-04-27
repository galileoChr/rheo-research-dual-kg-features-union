"""
Extract a connected SNOMED clinical subgraph for OC-LRT.

Strategy:
  1. Seed with all disorders that have ≥1 clinical attribute (finding_site,
     morphology, or causative_agent) — these are the "diagnosis" targets.
  2. Expand one hop: include every concept referenced as a relationship
     target of any seed (body structures, morphologies, organisms, parent
     disorders).
  3. Reverse-expand: include findings whose finding_site overlaps with any
     seed's finding_site — these are the symptom concepts.
  4. Sort by semantic tag priority and cap at --limit (default 5000).

Output CSV has the same columns as snomed_1k.csv so all downstream code
(snomed_strings.py, test_a_geometry.py, etc.) works unchanged.

Usage:
  python scripts/extract_snomed_subgraph.py --output oc-lrt/snomed_5k.csv
  python scripts/extract_snomed_subgraph.py --output oc-lrt/snomed_5k.csv --limit 5000
  python scripts/extract_snomed_subgraph.py --output oc-lrt/snomed_5k.csv --dry-run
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

CONCEPTS_FILE     = BASE / "sct2_Concept_Snapshot_INT_20260401.txt"
DESCRIPTIONS_FILE = BASE / "sct2_Description_Snapshot-en_INT_20260401.txt"
RELS_FILE         = BASE / "sct2_Relationship_Snapshot_INT_20260401.txt"
LANG_FILE         = LANG_BASE / "der2_cRefset_LanguageSnapshot-en_INT_20260401.txt"

# Relationship type SCTIDs
IS_A             = "116680003"
FINDING_SITE     = "363698007"
ASSOC_MORPHOLOGY = "116676008"
CAUSATIVE_AGENT  = "246075003"

# Description type SCTIDs
FSN_TYPE         = "900000000000003001"
SYNONYM_TYPE     = "900000000000013009"
PREFERRED        = "900000000000548007"

# Per-tag caps (as fractions of total limit).
# Disorders are the seed/target concepts; the rest are the bridge concepts
# that make the graph connected for neighborhood geometry tests.
TAG_CAPS_FRACTION = {
    "disorder":                0.40,   # ~2000 — diagnosis targets
    "finding":                 0.20,   # ~1000 — symptoms / clinical signs
    "body structure":          0.20,   # ~1000 — finding site bridges
    "morphologic abnormality": 0.10,   # ~500  — tissue change bridges
    "organism":                0.06,   # ~300  — causative agent bridges
    "substance":               0.04,   # ~200  — drug/toxin agents
}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_preferred_terms(desc_file: Path, lang_file: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Returns (preferred_term_map, fsn_map) both keyed by conceptId."""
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

    preferred = {**fsn, **pt}  # PT overrides FSN where available
    return preferred, fsn


def extract_semantic_tag(fsn_term: str) -> str:
    if "(" in fsn_term and fsn_term.endswith(")"):
        return fsn_term[fsn_term.rfind("(") + 1:-1]
    return ""


def load_active_concept_ids(concepts_file: Path) -> set[str]:
    ids = set()
    with open(concepts_file, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["active"] == "1":
                ids.add(row["id"])
    return ids


def load_relationships(rels_file: Path, active_ids: set[str]) -> dict[str, dict[str, list[str]]]:
    """Returns {sourceId: {typeId: [destinationId, ...]}} for active concepts only."""
    rels: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    with open(rels_file, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["active"] != "1":
                continue
            src = row["sourceId"]
            dst = row["destinationId"]
            if src in active_ids and dst in active_ids:
                rels[src][row["typeId"]].append(dst)
    return rels


def build_subgraph(
    active_ids: set[str],
    rels: dict[str, dict[str, list[str]]],
    fsn_map: dict[str, str],
    limit: int,
) -> set[str]:
    """Return the set of SCTIDs to include in the subgraph."""

    def tag(sctid: str) -> str:
        return extract_semantic_tag(fsn_map.get(sctid, ""))

    # ── Step 1: Seed disorders ─────────────────────────────────────────────
    CLINICAL_ATTRS = {FINDING_SITE, ASSOC_MORPHOLOGY, CAUSATIVE_AGENT}
    seed_disorders: set[str] = set()
    for sctid in active_ids:
        if tag(sctid) != "disorder":
            continue
        concept_rels = rels.get(sctid, {})
        if any(concept_rels.get(attr) for attr in CLINICAL_ATTRS):
            seed_disorders.add(sctid)

    log(f"  Seed disorders (with clinical attributes): {len(seed_disorders):,}")

    # ── Step 2: Expand — pull all relationship targets of seed disorders ───
    expansion: set[str] = set(seed_disorders)
    for sctid in seed_disorders:
        for type_id, dests in rels.get(sctid, {}).items():
            expansion.update(dests)

    log(f"  After 1-hop expansion: {len(expansion):,}")

    # ── Step 3: Reverse-expand — findings sharing a finding_site with seeds ─
    # Build index: body_structure -> set of concepts with that finding_site
    site_to_concepts: dict[str, set[str]] = defaultdict(set)
    for sctid in active_ids:
        for site in rels.get(sctid, {}).get(FINDING_SITE, []):
            site_to_concepts[site].add(sctid)

    # Get all finding sites referenced by seed disorders
    seed_sites: set[str] = set()
    for sctid in seed_disorders:
        seed_sites.update(rels.get(sctid, {}).get(FINDING_SITE, []))

    # Include all findings/disorders that share a site with seeds
    for site in seed_sites:
        for sctid in site_to_concepts[site]:
            if tag(sctid) in ("finding", "disorder"):
                expansion.add(sctid)

    log(f"  After reverse site expansion (findings): {len(expansion):,}")

    # ── Step 4: Per-tag capped selection ──────────────────────────────────
    # Group expansion by semantic tag
    by_tag: dict[str, list[str]] = defaultdict(list)
    for sctid in expansion:
        t = tag(sctid)
        by_tag[t].append(sctid)

    selected: set[str] = set()

    for cap_tag, fraction in TAG_CAPS_FRACTION.items():
        cap = int(limit * fraction)
        bucket = by_tag.get(cap_tag, [])
        # Within each tag, prefer concepts with more relationships (richer/better-connected)
        bucket.sort(key=lambda s: -sum(len(v) for v in rels.get(s, {}).values()))
        take = bucket[:cap]
        selected.update(take)
        log(f"    {cap_tag}: {len(take):,} / {cap} cap (pool: {len(bucket):,})")

    log(f"  Selected after per-tag caps: {len(selected):,}")

    # Fill any remaining slots (rounding slack) from disorders pool
    if len(selected) < limit:
        disorder_pool = [s for s in by_tag.get("disorder", []) if s not in selected]
        disorder_pool.sort(key=lambda s: -sum(len(v) for v in rels.get(s, {}).values()))
        extras = disorder_pool[:limit - len(selected)]
        selected.update(extras)
        if extras:
            log(f"    (disorder overflow): added {len(extras):,}")

    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true",
                        help="Build subgraph and print stats, don't write CSV")
    args = parser.parse_args()

    log("Loading active concepts...")
    active_ids = load_active_concept_ids(CONCEPTS_FILE)
    log(f"  {len(active_ids):,} active concepts")

    log("Loading preferred terms and FSNs...")
    preferred, fsn_map = load_preferred_terms(DESCRIPTIONS_FILE, LANG_FILE)
    log(f"  {len(preferred):,} concepts with preferred terms")

    log("Loading relationships...")
    rels = load_relationships(RELS_FILE, active_ids)
    log(f"  {len(rels):,} concepts with outgoing relationships")

    log(f"\nBuilding connected subgraph (target: {args.limit:,} concepts)...")
    subgraph_ids = build_subgraph(active_ids, rels, fsn_map, args.limit)
    log(f"\nSubgraph size: {len(subgraph_ids):,} concepts")

    # ── Stats ──────────────────────────────────────────────────────────────
    from collections import Counter
    tag_counts: Counter = Counter()
    has_parents = has_site = has_morpho = has_agent = 0
    for sctid in subgraph_ids:
        t = extract_semantic_tag(fsn_map.get(sctid, ""))
        tag_counts[t] += 1
        r = rels.get(sctid, {})
        if r.get(IS_A):             has_parents += 1
        if r.get(FINDING_SITE):     has_site += 1
        if r.get(ASSOC_MORPHOLOGY): has_morpho += 1
        if r.get(CAUSATIVE_AGENT):  has_agent += 1

    log("\nSemantic tag breakdown:")
    for tag, count in tag_counts.most_common(12):
        log(f"  {count:5,}  {tag or '(none)'}")

    log(f"\nRelationship coverage (within subgraph):")
    n = len(subgraph_ids)
    log(f"  IS-A parents   : {has_parents:,}/{n} ({has_parents/n:.0%})")
    log(f"  finding_site   : {has_site:,}/{n} ({has_site/n:.0%})")
    log(f"  morphology     : {has_morpho:,}/{n} ({has_morpho/n:.0%})")
    log(f"  causative_agent: {has_agent:,}/{n} ({has_agent/n:.0%})")

    # Check in-vocabulary connectivity: how many parent terms are in subgraph?
    subgraph_preferred = {preferred.get(s, "") for s in subgraph_ids}
    in_vocab_parents = 0
    total_parent_refs = 0
    for sctid in subgraph_ids:
        for parent_id in rels.get(sctid, {}).get(IS_A, []):
            total_parent_refs += 1
            if preferred.get(parent_id, "") in subgraph_preferred:
                in_vocab_parents += 1
    if total_parent_refs:
        log(f"\nIn-vocabulary parent coverage: {in_vocab_parents}/{total_parent_refs} "
            f"({in_vocab_parents/total_parent_refs:.1%}) — was 0.5% before!")

    if args.dry_run:
        log("\n[DRY RUN] Skipping CSV write.")
        return

    # ── Write CSV ──────────────────────────────────────────────────────────
    def resolve(sctid: str, type_id: str) -> str:
        dest_ids = rels.get(sctid, {}).get(type_id, [])
        names = [preferred.get(d, d) for d in dest_ids if preferred.get(d)]
        return "|".join(names)

    fieldnames = ["sctid", "preferred_term", "semantic_tag",
                  "parents", "finding_site", "assoc_morphology", "causative_agent"]

    rows = []
    for sctid in sorted(subgraph_ids):
        term = preferred.get(sctid, "")
        if not term:
            continue
        fsn_term = fsn_map.get(sctid, term)
        rows.append({
            "sctid": sctid,
            "preferred_term": term,
            "semantic_tag": extract_semantic_tag(fsn_term),
            "parents":          resolve(sctid, IS_A),
            "finding_site":     resolve(sctid, FINDING_SITE),
            "assoc_morphology": resolve(sctid, ASSOC_MORPHOLOGY),
            "causative_agent":  resolve(sctid, CAUSATIVE_AGENT),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    log(f"\nWrote {len(rows):,} rows → {args.output}")


if __name__ == "__main__":
    main()
