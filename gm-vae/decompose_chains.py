"""Decompose document graph reasoning chains into SNOMED motif patterns."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import log_json, write_json

try:
    import networkx as nx
except ImportError:
    print("networkx not installed.", file=sys.stderr)
    sys.exit(1)

SOURCE_TAGS = {"finding", "morphologic_abnormality"}
TARGET_TAGS = {"disorder", "substance", "procedure"}


def build_motif_index(motifs: list[dict]) -> dict:
    """Build lookup: (src_tag, rel_type, dst_tag) → motif_id for size-2 motifs."""
    index: dict[tuple, str] = {}
    for m in motifs:
        if m["size"] == 2:
            e = m["pattern"]["edges"][0]
            nodes = {n["role"]: n["semantic_tag"] for n in m["pattern"]["nodes"]}
            key = (nodes[e["source"]], e["type"], nodes[e["target"]])
            if key not in index:
                index[key] = m["motif_id"]
    return index


def build_motif3_index(motifs: list[dict]) -> dict:
    """Build lookup for size-3 path motifs: (tA, r1, tB, r2, tC) → motif_id."""
    index: dict[tuple, str] = {}
    for m in motifs:
        if m["size"] != 3:
            continue
        nodes = {n["role"]: n["semantic_tag"] for n in m["pattern"]["nodes"]}
        edges = m["pattern"]["edges"]
        # Only index path motifs (A→B→C)
        for mid in nodes:
            incoming = [e for e in edges if e["target"] == mid]
            outgoing = [e for e in edges if e["source"] == mid]
            if len(incoming) == 1 and len(outgoing) == 1:
                left = incoming[0]["source"]
                right = outgoing[0]["target"]
                key = (nodes[left], incoming[0]["type"], nodes[mid], outgoing[0]["type"], nodes[right])
                if key not in index:
                    index[key] = m["motif_id"]
                break
    return index


def get_node_tag(G: nx.DiGraph, node: str) -> str:
    return G.nodes[node].get("semantic_tag", "unknown")


def decompose_chain(chain: list[str], G: nx.DiGraph, motif2: dict, motif3: dict) -> dict:
    edges = []
    for i in range(len(chain) - 1):
        u, v = chain[i], chain[i + 1]
        data = G.edges[u, v] if G.has_edge(u, v) else {}
        edges.append({
            "source": u,
            "source_term": G.nodes[u].get("term", u),
            "source_tag": get_node_tag(G, u),
            "rel_type": data.get("rel_type", "UNKNOWN"),
            "target": v,
            "target_term": G.nodes[v].get("term", v),
            "target_tag": get_node_tag(G, v),
            "evidence": data.get("evidence", ""),
            "passage_id": data.get("passage_id", ""),
            "source_db": data.get("source_db", "unknown"),
        })

    matched_edges: set[int] = set()
    matched_motifs = []

    # Size-3 path matches (take priority)
    for i in range(len(edges) - 1):
        e1, e2 = edges[i], edges[i + 1]
        key3 = (e1["source_tag"], e1["rel_type"], e1["target_tag"], e2["rel_type"], e2["target_tag"])
        mid = motif3.get(key3)
        if mid:
            matched_edges.update([i, i + 1])
            matched_motifs.append({"motif_id": mid, "edge_indices": [i, i + 1], "size": 3})

    # Size-2 matches for remaining edges
    for i, e in enumerate(edges):
        if i in matched_edges:
            continue
        key2 = (e["source_tag"], e["rel_type"], e["target_tag"])
        mid = motif2.get(key2)
        if mid:
            matched_edges.add(i)
            matched_motifs.append({"motif_id": mid, "edge_indices": [i], "size": 2})

    unmatched = [
        {"edge_index": i, "pattern": f"{e['source_tag']} --{e['rel_type']}--> {e['target_tag']}"}
        for i, e in enumerate(edges) if i not in matched_edges
    ]
    coverage = len(matched_edges) / max(1, len(edges))
    doc_edges = sum(1 for e in edges if e["source_db"] == "document")
    provenance = doc_edges / max(1, len(edges))

    return {
        "chain": [G.nodes[n].get("term", n) for n in chain],
        "node_ids": chain,
        "edges": edges,
        "matched_motifs": matched_motifs,
        "unmatched_edges": unmatched,
        "motif_coverage": round(coverage, 3),
        "chain_length": len(edges),
        "provenance_completeness": round(provenance, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-graph", default="gm-vae/data/doc_graph_merged.gpickle")
    parser.add_argument("--motifs", default="gm-vae/data/motifs.json")
    parser.add_argument("--output-dir", default="gm-vae/results/chains")
    parser.add_argument("--max-path-length", type=int, default=5)
    parser.add_argument("--max-chains", type=int, default=500)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading graph and motifs...", flush=True)
    with open(args.doc_graph, "rb") as f:
        G = pickle.load(f)
    motifs = json.loads(Path(args.motifs).read_text())

    motif2 = build_motif_index(motifs)
    motif3 = build_motif3_index(motifs)
    print(f"Motif index: {len(motif2)} size-2, {len(motif3)} size-3 path patterns", flush=True)

    # Identify source and target nodes
    sources = [n for n in G.nodes() if G.nodes[n].get("semantic_tag") in SOURCE_TAGS]
    targets = [n for n in G.nodes() if G.nodes[n].get("semantic_tag") in TARGET_TAGS]
    print(f"Source nodes: {len(sources)}, target nodes: {len(targets)}", flush=True)

    # Find reasoning chains
    chains_raw = []
    for src in sources:
        for tgt in targets:
            if src == tgt:
                continue
            try:
                paths = list(nx.all_simple_paths(G, src, tgt, cutoff=args.max_path_length))
                chains_raw.extend(paths)
            except nx.NetworkXError:
                continue
            if len(chains_raw) >= args.max_chains:
                break
        if len(chains_raw) >= args.max_chains:
            break

    print(f"Chains found: {len(chains_raw)}", flush=True)

    # Decompose each chain
    decomposed = []
    for chain in chains_raw:
        result = decompose_chain(chain, G, motif2, motif3)
        decomposed.append(result)

    # Aggregate stats
    coverages = [c["motif_coverage"] for c in decomposed]
    unique_motifs: set[str] = set()
    unmatched_patterns: defaultdict[str, int] = defaultdict(int)
    for c in decomposed:
        for m in c["matched_motifs"]:
            unique_motifs.add(m["motif_id"])
        for u in c["unmatched_edges"]:
            unmatched_patterns[u["pattern"]] += 1

    stats = {
        "total_chains": len(decomposed),
        "mean_motif_coverage": round(sum(coverages) / max(1, len(coverages)), 3),
        "fully_covered_chains": sum(1 for c in coverages if c == 1.0),
        "chains_above_0.7_coverage": sum(1 for c in coverages if c >= 0.7),
        "unique_motifs_used": len(unique_motifs),
        "mean_chain_length": round(sum(c["chain_length"] for c in decomposed) / max(1, len(decomposed)), 2),
        "unmatched_edge_types": dict(sorted(unmatched_patterns.items(), key=lambda x: -x[1])[:20]),
    }

    # Human-readable top-10 chains
    top10 = sorted(decomposed, key=lambda c: (-c["motif_coverage"], -c["chain_length"]))[:10]
    report_lines = []
    for rank, chain in enumerate(top10, 1):
        report_lines.append(f"\nChain {rank}: {' → '.join(chain['chain'])}")
        report_lines.append(f"  Coverage: {chain['motif_coverage']:.1%}  Length: {chain['chain_length']}")
        for i, edge in enumerate(chain["edges"]):
            motif_match = next((m for m in chain["matched_motifs"] if i in m["edge_indices"]), None)
            motif_str = f"Motif: {motif_match['motif_id']} (size-{motif_match['size']})" if motif_match else "UNMATCHED"
            report_lines.append(
                f"  Edge {i+1}: {edge['source_term']} --{edge['rel_type']}--> {edge['target_term']}"
            )
            report_lines.append(f"    {motif_str}")
            if edge["evidence"] and edge["evidence"] != "SNOMED CT ontology":
                report_lines.append(f"    Evidence: \"{edge['evidence'][:100]}\" ({edge['passage_id']})")

    write_json(str(out / "reasoning_chains.json"), decomposed)
    write_json(str(out / "chain_stats.json"), stats)
    write_json(str(out / "unmatched_patterns.json"),
               [{"pattern": p, "count": c} for p, c in
                sorted(unmatched_patterns.items(), key=lambda x: -x[1])])
    (out / "example_chains.txt").write_text("\n".join(report_lines))

    log_json("RESULT", "chains", "done", "Decomposition complete",
             total_chains=len(decomposed),
             mean_coverage=stats["mean_motif_coverage"],
             fully_covered=stats["fully_covered_chains"])
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
