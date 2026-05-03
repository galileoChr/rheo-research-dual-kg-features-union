"""Visualize document knowledge graph and example reasoning chain."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import log_json

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import networkx as nx
except ImportError as e:
    print(f"Missing dependency: {e}", file=sys.stderr)
    sys.exit(1)

TAG_COLORS = {
    "disorder": "#e15759",
    "finding": "#4e79a7",
    "body_structure": "#59a14f",
    "organism": "#f28e2b",
    "substance": "#17becf",
    "procedure": "#9c755f",
    "morphologic_abnormality": "#edc948",
    "qualifier_value": "#bab0ac",
    "unknown": "#d3d3d3",
}


def abbreviate(term: str, max_len: int = 22) -> str:
    return term if len(term) <= max_len else term[:max_len - 1] + "…"


def draw_doc_graph(G: nx.DiGraph, out_path: Path) -> None:
    # Use largest weakly connected component if graph is large
    if G.number_of_nodes() > 50:
        largest = max(nx.weakly_connected_components(G), key=len)
        G = G.subgraph(largest).copy()

    fig, ax = plt.subplots(figsize=(16, 10))
    pos = nx.spring_layout(G, seed=42, k=2.0)

    node_colors = [TAG_COLORS.get(G.nodes[n].get("semantic_tag", "unknown"), "#d3d3d3") for n in G.nodes()]
    edge_widths = [2.5 if G.edges[u, v].get("source_db") == "document" else 0.8 for u, v in G.edges()]
    edge_colors = ["#333333" if G.edges[u, v].get("source_db") == "document" else "#aaaaaa" for u, v in G.edges()]

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=600, ax=ax, alpha=0.9)
    nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color=edge_colors,
                           arrows=True, arrowsize=12, ax=ax, alpha=0.7,
                           connectionstyle="arc3,rad=0.05")
    labels = {n: abbreviate(G.nodes[n].get("term", str(n))) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, font_size=7, ax=ax)
    edge_labels = {(u, v): G.edges[u, v].get("rel_type", "")[:12] for u, v in G.edges()
                   if G.edges[u, v].get("source_db") == "document"}
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=6, ax=ax, alpha=0.8)

    legend = [mpatches.Patch(color=c, label=t) for t, c in TAG_COLORS.items() if t != "unknown"]
    ax.legend(handles=legend, loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title("Document Knowledge Graph (thick=document edge, thin=SNOMED edge)", fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def draw_chain(chain: dict, out_path: Path) -> None:
    n = len(chain["edges"])
    fig, ax = plt.subplots(figsize=(max(10, n * 3), 4))
    ax.set_xlim(-0.5, n + 0.5)
    ax.set_ylim(-1, 2)
    ax.axis("off")

    x_nodes = list(range(n + 1))
    for i, x in enumerate(x_nodes):
        node_id = chain["node_ids"][i]
        tag = chain["edges"][i]["source_tag"] if i < n else chain["edges"][-1]["target_tag"]
        color = TAG_COLORS.get(tag, "#d3d3d3")
        term = abbreviate(chain["chain"][i], 20)
        rect = mpatches.FancyBboxPatch((x - 0.4, 0.2), 0.8, 0.6,
                                       boxstyle="round,pad=0.05", color=color, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x, 0.5, term, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(x, 0.15, f"[{tag}]", ha="center", va="top", fontsize=6, color="#555")

    for i, edge in enumerate(chain["edges"]):
        x_mid = i + 0.5
        rel = edge["rel_type"]
        db = edge["source_db"]
        color = "#111" if db == "document" else "#aaa"
        ax.annotate("", xy=(i + 1 - 0.4, 0.5), xytext=(i + 0.4, 0.5),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.8))
        ax.text(x_mid, 0.72, rel, ha="center", va="bottom", fontsize=7, color=color)

        motif_match = next((m for m in chain["matched_motifs"] if i in m["edge_indices"]), None)
        motif_str = motif_match["motif_id"] if motif_match else "UNMATCHED"
        motif_color = "#2ca02c" if motif_match else "#d62728"
        ax.text(x_mid, 0.18, motif_str, ha="center", va="top", fontsize=6,
                color=motif_color, style="italic")

        if edge.get("passage_id") and edge["passage_id"] != "snomed":
            ax.text(x_mid, -0.05, f"({edge['passage_id']})", ha="center",
                    va="top", fontsize=5.5, color="#888")

    title = f"Reasoning chain (coverage={chain['motif_coverage']:.0%}): {' → '.join(chain['chain'][:4])}"
    ax.set_title(title, fontsize=10, pad=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-graph", default="gm-vae/data/doc_graph_merged.gpickle")
    parser.add_argument("--chains", default="gm-vae/results/chains/reasoning_chains.json")
    parser.add_argument("--output-dir", default="gm-vae/figures")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.doc_graph, "rb") as f:
        G = pickle.load(f)
    draw_doc_graph(G, out / "doc_knowledge_graph.png")

    chains = json.loads(Path(args.chains).read_text())
    if chains:
        best = max(chains, key=lambda c: (c["motif_coverage"], c["chain_length"]))
        draw_chain(best, out / "reasoning_chain_example.png")

    log_json("RESULT", "viz", "done", "Figures saved", output_dir=str(out))


if __name__ == "__main__":
    main()
