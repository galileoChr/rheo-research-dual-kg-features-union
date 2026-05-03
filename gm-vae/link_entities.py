"""Link extracted entity mentions to SNOMED SCTIDs via fuzzy matching."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import log_json, write_json


def build_snomed_term_index(G) -> dict[str, str]:
    return {
        data.get("preferred_term", "").lower(): node
        for node, data in G.nodes(data=True)
        if data.get("preferred_term")
    }


def link_entity(text: str, term_index: dict[str, str], process, fuzz, threshold: int = 80):
    query = text.lower().strip()

    # Exact match first
    if query in term_index:
        sctid = term_index[query]
        return sctid, query, 100

    # Fuzzy match
    match = process.extractOne(query, term_index.keys(), scorer=fuzz.token_sort_ratio, score_cutoff=threshold)
    if match:
        term, score, _ = match
        return term_index[term], term, score

    # Substring fallback: entity text as substring of SNOMED term
    for term, sctid in term_index.items():
        if query in term and len(query) >= 4:
            return sctid, term, 75

    return None, None, 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="gm-vae/data/extracted_triples.json")
    parser.add_argument("--snomed-graph", default="gm-vae/data/snomed_graph.gpickle")
    parser.add_argument("--output", default="gm-vae/data/linked_triples.json")
    parser.add_argument("--stats-output", default="gm-vae/data/linking_stats.json")
    parser.add_argument("--threshold", type=int, default=80)
    args = parser.parse_args()

    try:
        from rapidfuzz import fuzz, process
    except ImportError:
        print("rapidfuzz not installed. Run: pip install rapidfuzz", file=sys.stderr)
        sys.exit(1)

    print("Loading SNOMED graph...", flush=True)
    with open(args.snomed_graph, "rb") as f:
        G = pickle.load(f)
    term_index = build_snomed_term_index(G)
    print(f"SNOMED terms indexed: {len(term_index):,}", flush=True)

    passages = json.loads(Path(args.input).read_text())

    linked_triples = []
    all_entities: set[str] = set()
    linked_entities: set[str] = set()
    unlinked: list[str] = []
    match_scores: list[float] = []

    for passage in passages:
        for triple in passage["triples"]:
            all_entities.add(triple["subject"])
            all_entities.add(triple["object"])

            s_sctid, s_term, s_score = link_entity(triple["subject"], term_index, process, fuzz, args.threshold)
            o_sctid, o_term, o_score = link_entity(triple["object"], term_index, process, fuzz, args.threshold)

            if s_sctid:
                linked_entities.add(triple["subject"])
                match_scores.append(s_score)
            else:
                unlinked.append(triple["subject"])

            if o_sctid:
                linked_entities.add(triple["object"])
                match_scores.append(o_score)
            else:
                unlinked.append(triple["object"])

            linked_triples.append({
                "subject": triple["subject"],
                "subject_type": triple.get("subject_type", ""),
                "subject_sctid": s_sctid,
                "subject_snomed_term": s_term,
                "subject_match_score": s_score,
                "predicate": triple["predicate"],
                "object": triple["object"],
                "object_type": triple.get("object_type", ""),
                "object_sctid": o_sctid,
                "object_snomed_term": o_term,
                "object_match_score": o_score,
                "evidence": triple.get("evidence", ""),
                "passage_id": triple.get("passage_id", passage["passage_id"]),
                "section": passage["section"],
            })

    unique_unlinked = sorted(set(unlinked))
    link_rate = len(linked_entities) / max(1, len(all_entities))
    mean_score = sum(match_scores) / max(1, len(match_scores))

    stats = {
        "total_entities": len(all_entities),
        "linked_to_snomed": len(linked_entities),
        "link_rate": round(link_rate, 3),
        "unlinked_entities": unique_unlinked,
        "mean_match_score": round(mean_score, 1),
        "total_linked_triples": len(linked_triples),
        "triples_with_both_linked": sum(
            1 for t in linked_triples if t["subject_sctid"] and t["object_sctid"]
        ),
    }

    write_json(args.output, linked_triples)
    write_json(args.stats_output, stats)
    log_json("RESULT", "link", "done", "Entity linking complete",
             total=len(all_entities), linked=len(linked_entities), rate=round(link_rate, 3))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
