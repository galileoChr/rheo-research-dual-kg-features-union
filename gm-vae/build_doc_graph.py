"""Build a document knowledge graph from linked triples, merged with SNOMED edges."""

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

try:
    import networkx as nx
except ImportError:
    print("networkx not installed.", file=sys.stderr)
    sys.exit(1)


def build_doc_graph(linked_triples: list[dict]) -> nx.DiGraph:
    G = nx.DiGraph()
    for t in linked_triples:
        if not t["subject_sctid"] or not t["object_sctid"]:
            continue
        for role in ("subject", "object"):
            sctid = t[f"{role}_sctid"]
            if sctid not in G:
                G.add_node(sctid,
                           term=t.get(f"{role}_snomed_term", t[role]),
                           semantic_tag=t.get(f"{role}_type", ""),
                           source_db="document")
        G.add_edge(
            t["subject_sctid"],
            t["object_sctid"],
            rel_type=t["predicate"],
            evidence=t.get("evidence", ""),
            passage_id=t.get("passage_id", ""),
            section=t.get("section", ""),
            source_db="document",
        )
    return G


def merge_with_snomed(G_doc: nx.DiGraph, G_snomed: nx.DiGraph) -> nx.DiGraph:
    G_merged = G_doc.copy()
    doc_nodes = set(G_doc.nodes())
    added = 0
    for u in doc_nodes:
        if u not in G_snomed:
            continue
        for v in G_snomed.neighbors(u):
            if v in doc_nodes and not G_merged.has_edge(u, v):
                data = G_snomed.edges[u, v]
                G_merged.add_edge(u, v,
                                  rel_type=data.get("rel_type", "UNKNOWN"),
                                  evidence="SNOMED CT ontology",
                                  passage_id="snomed",
                                  source_db="snomed_ct")
                added += 1
    log_json("INFO", "doc_graph", "merge", "SNOMED edges added", count=added)
    return G_merged


def graph_stats(G: nx.DiGraph, label: str) -> dict:
    doc_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("source_db") == "document")
    snomed_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("source_db") == "snomed_ct")
    isolated = list(nx.isolates(G))
    components = nx.number_weakly_connected_components(G)
    return {
        "label": label,
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "document_edges": doc_edges,
        "snomed_edges": snomed_edges,
        "weakly_connected_components": components,
        "isolated_nodes": len(isolated),
        "isolated_node_terms": [G.nodes[n].get("term", n) for n in isolated[:10]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="gm-vae/data/linked_triples.json")
    parser.add_argument("--snomed-graph", default="gm-vae/data/snomed_graph.gpickle")
    parser.add_argument("--output-dir", default="gm-vae/data")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    linked_triples = json.loads(Path(args.input).read_text())

    print("Building document graph...", flush=True)
    G_doc = build_doc_graph(linked_triples)
    log_json("INFO", "doc_graph", "build", "Document graph built",
             nodes=G_doc.number_of_nodes(), edges=G_doc.number_of_edges())

    print("Loading SNOMED graph for merge...", flush=True)
    with open(args.snomed_graph, "rb") as f:
        G_snomed = pickle.load(f)

    G_merged = merge_with_snomed(G_doc, G_snomed)

    with open(out / "doc_graph.gpickle", "wb") as f:
        pickle.dump(G_doc, f)
    with open(out / "doc_graph_merged.gpickle", "wb") as f:
        pickle.dump(G_merged, f)

    stats = {
        "doc_graph": graph_stats(G_doc, "document-only"),
        "merged_graph": graph_stats(G_merged, "document+snomed"),
    }
    write_json(str(out / "doc_graph_stats.json"), stats)
    log_json("RESULT", "doc_graph", "done", "Graphs saved",
             doc_nodes=G_doc.number_of_nodes(), merged_nodes=G_merged.number_of_nodes())
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
