"""
Publication-quality figures for the OC-LRT reasoning trace analysis.

Figure 1 — SNOMED Concept Activation Heatmap (3 selected concepts)
Figure 2 — Concept Emergence Histogram by layer
Figure 3 — Reconstruction Quality vs k (dual axis: recon error + top-5 accuracy)
Figure 4 — Reasoning Flow (precursor categories → target categories at layer 26)

Outputs: figures/*.png and figures/*.pdf (300 DPI)

Usage:
    python visualize_traces.py [--traces-dir ...] [--analysis-dir ...] [--decomp-dir ...] [--output-dir ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LOCAL_ROOT = Path(__file__).parent
LAYERS     = [20, 22, 24, 26, 28, 30]


def save_fig(fig, out_dir: Path, stem: str) -> None:
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"  Saved {png.name} and {pdf.name}")


def fig1_heatmap(traces: list[dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    # Select 3 disorders with the richest traces at layer 26
    disorders = [t for t in traces if t.get("semantic_tag") == "disorder"]
    # Score = weight of target concept at layer 26
    scored = [(t, t["target_weights_by_layer"].get("26", 0.0)) for t in disorders]
    scored.sort(key=lambda x: -x[1])
    selected = [s[0] for s in scored[:3]]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, trace in zip(axes, selected):
        # Union of top active concepts across all layers for this concept
        concept_sctids: dict[str, str] = {}  # sctid -> term
        for layer in LAYERS:
            for entry in trace["layers"].get(str(layer), []):
                concept_sctids[entry["sctid"]] = entry["term"]

        # Sort by total weight across layers (most active first, cap at 12 for readability)
        total_weight: dict[str, float] = {s: 0.0 for s in concept_sctids}
        for layer in LAYERS:
            for entry in trace["layers"].get(str(layer), []):
                total_weight[entry["sctid"]] = total_weight.get(entry["sctid"], 0.0) + abs(entry["weight"])
        top_sctids = sorted(concept_sctids.keys(), key=lambda s: -total_weight[s])[:12]
        top_terms  = [concept_sctids[s][:28] for s in top_sctids]

        # Build weight matrix: (n_layers, n_top_concepts)
        W = np.zeros((len(LAYERS), len(top_sctids)), dtype=np.float32)
        for li, layer in enumerate(LAYERS):
            for entry in trace["layers"].get(str(layer), []):
                if entry["sctid"] in top_sctids:
                    ci = top_sctids.index(entry["sctid"])
                    W[li, ci] = abs(entry["weight"])

        im = ax.imshow(W, aspect="auto", cmap="Blues", vmin=0, vmax=W.max() or 1)
        ax.set_xticks(range(len(top_sctids)))
        ax.set_xticklabels(top_terms, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(LAYERS)))
        ax.set_yticklabels([f"Layer {l}" for l in LAYERS], fontsize=8)
        ax.set_title(trace["preferred_term"][:50], fontsize=9, pad=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="OMP weight")

    fig.suptitle("SNOMED Concept Activation Across Transformer Depth", fontsize=12, y=1.01)
    plt.tight_layout()
    save_fig(fig, out_dir, "heatmap_traces")
    plt.close(fig)


def fig2_emergence(analysis_dir: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    dist = json.loads((analysis_dir / "emergence_distribution.json").read_text())
    summary = json.loads((analysis_dir / "trace_summary.json").read_text())
    n = summary["n_concepts"]

    layer_keys = [f"layer_{l}" for l in LAYERS]
    counts = [dist.get(k, 0) for k in layer_keys]
    never  = dist.get("never", 0)
    labels = [str(l) for l in LAYERS] + ["never"]
    vals   = counts + [never]
    colors = ["#2171b5" if l != "layer_24" else "#ef3b2c" for l in layer_keys] + ["#888888"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, vals, color=colors, width=0.65)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(v), ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Transformer Layer", fontsize=10)
    ax.set_ylabel("Number of Concepts", fontsize=10)
    ax.set_title(f"Layer of Concept Emergence (n={n})\n"
                 f"Target concept weight > 0.1 threshold", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)

    # Annotate layer 24 dip
    dip_count = summary.get("layer_24_dip_count", 0)
    ax.annotate(f"Layer-24 local-attention\ndip: {dip_count} concepts\n"
                f"disappear then return at 26",
                xy=(labels.index("24"), dist.get("layer_24", 0) + 5),
                xytext=(3.5, max(vals) * 0.6),
                fontsize=8, color="#ef3b2c",
                arrowprops=dict(arrowstyle="->", color="#ef3b2c", lw=1.2))

    plt.tight_layout()
    save_fig(fig, out_dir, "emergence_histogram")
    plt.close(fig)


def fig3_reconstruction(decomp_dir: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    acc_path = decomp_dir / "accuracy_by_k.json"
    coh_path = decomp_dir / "coherence_by_k.json"
    if not acc_path.exists():
        print("  [skip] accuracy_by_k.json not found — run sparse_decompose.py first")
        return

    acc = json.loads(acc_path.read_text())
    coh = json.loads(coh_path.read_text())
    ks  = sorted(int(k) for k in acc.keys())

    recon_errs  = [acc[str(k)]["mean_recon_error"]    for k in ks]
    omp_top5    = [acc[str(k)]["omp_top5"]             for k in ks]
    cos_top5    = [acc[str(k)]["cos_top5"]             for k in ks]
    coherences  = [coh[str(k)]["mean_pairwise_jaccard"] for k in ks]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    l1, = ax1.plot(ks, recon_errs, "o-", color="#2171b5", label="Recon error (normalized)", lw=2)
    l2, = ax2.plot(ks, omp_top5,   "s--", color="#238b45", label="OMP top-5 accuracy", lw=2)
    l3, = ax2.plot(ks, cos_top5,   "^:",  color="#ef3b2c", label="Cosine top-5 baseline", lw=2)

    ax1.set_xlabel("k (number of active concepts)", fontsize=10)
    ax1.set_ylabel("Normalized reconstruction error", fontsize=10, color="#2171b5")
    ax2.set_ylabel("Top-5 accuracy", fontsize=10, color="#238b45")
    ax1.tick_params(axis="y", labelcolor="#2171b5")
    ax2.tick_params(axis="y", labelcolor="#238b45")
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    lines  = [l1, l2, l3]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", fontsize=9)
    ax1.set_title("Sparse Decomposition Quality vs Number of Active Concepts", fontsize=11)
    ax1.set_xticks(ks)

    plt.tight_layout()
    save_fig(fig, out_dir, "reconstruction_vs_k")
    plt.close(fig)


def fig4_reasoning_flow(traces: list[dict], out_dir: Path) -> None:
    """
    Simplified grouped bar chart: precursor category at layers 20-22 vs target semantic tag at 26.
    Full Sankey requires external libs; this shows the same information more robustly.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # Category of concepts active at each layer, grouped by target semantic tag
    target_tags  = ["disorder", "finding", "body structure", "morphologic abnormality"]
    precursor_tags_by_target: dict[str, dict[str, int]] = {t: {} for t in target_tags}
    precursor_tag_set = set()

    for trace in traces:
        target_tag = trace.get("semantic_tag", "")
        if target_tag not in target_tags:
            continue
        for layer in ["20", "22"]:
            for entry in trace["layers"].get(layer, []):
                # Look up the semantic tag of the precursor concept
                ptag = entry.get("semantic_tag", "unknown")
                precursor_tags_by_target[target_tag][ptag] = \
                    precursor_tags_by_target[target_tag].get(ptag, 0) + 1
                precursor_tag_set.add(ptag)

    # Load concept semantic tags from SNOMED data (traces don't store them for each active concept)
    # Use top precursor tags regardless (we store the full trace)
    snomed_path = LOCAL_ROOT / "snomed_5k_strings.json"
    if snomed_path.exists():
        concepts = json.loads(snomed_path.read_text())
        idx_to_tag = {i: c.get("semantic_tag", "unknown") for i, c in enumerate(concepts)}

    # Recompute with actual semantic tags from snomed_5k_strings.json
    # traces store sctid, not tag, so we build an sctid->tag map
    sctid_to_tag = {c.get("sctid", ""): c.get("semantic_tag", "unknown") for c in concepts} \
        if snomed_path.exists() else {}

    precursor_tags_by_target = {t: {} for t in target_tags}
    for trace in traces:
        target_tag = trace.get("semantic_tag", "")
        if target_tag not in target_tags:
            continue
        for layer in ["20", "22"]:
            for entry in trace["layers"].get(layer, []):
                ptag = sctid_to_tag.get(entry["sctid"], "unknown")
                precursor_tags_by_target[target_tag][ptag] = \
                    precursor_tags_by_target[target_tag].get(ptag, 0) + 1

    # Top 5 precursor tags overall
    all_ptags: dict[str, int] = {}
    for d in precursor_tags_by_target.values():
        for tag, cnt in d.items():
            all_ptags[tag] = all_ptags.get(tag, 0) + cnt
    top_ptags = sorted(all_ptags.keys(), key=lambda t: -all_ptags[t])[:6]

    fig, axes = plt.subplots(1, len(target_tags), figsize=(16, 5), sharey=False)

    colors = plt.cm.Set2(np.linspace(0, 1, len(top_ptags)))
    for ax, ttag in zip(axes, target_tags):
        data  = precursor_tags_by_target[ttag]
        total = sum(data.values()) or 1
        vals  = [data.get(pt, 0) / total for pt in top_ptags]
        bars  = ax.barh(range(len(top_ptags)), vals, color=colors, height=0.65)
        ax.set_yticks(range(len(top_ptags)))
        ax.set_yticklabels([pt[:20] for pt in top_ptags], fontsize=8)
        ax.set_xlabel("Fraction of activations", fontsize=8)
        ax.set_title(ttag[:22], fontsize=9, pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(0, 1)

    fig.suptitle("Precursor Concept Categories at Layers 20–22\nby Target Concept Type (layer 26)",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    save_fig(fig, out_dir, "reasoning_flow")
    plt.close(fig)


def main(args: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")

    traces_dir   = Path(args.traces_dir)
    analysis_dir = Path(args.analysis_dir)
    decomp_dir   = Path(args.decomp_dir)
    out_dir      = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    traces_path = traces_dir / "traces.json"
    if not traces_path.exists():
        print(f"[ERROR] traces.json not found at {traces_path} — run reasoning_traces.py first")
        return

    print(f"Loading traces from {traces_path} ...")
    traces = json.loads(traces_path.read_text())
    print(f"  {len(traces)} concept traces loaded")

    print("\nFigure 1 — Activation heatmaps")
    fig1_heatmap(traces, out_dir)

    print("\nFigure 2 — Emergence histogram")
    fig2_emergence(analysis_dir, out_dir)

    print("\nFigure 3 — Reconstruction vs k")
    fig3_reconstruction(decomp_dir, out_dir)

    print("\nFigure 4 — Reasoning flow")
    fig4_reasoning_flow(traces, out_dir)

    print(f"\nAll figures saved to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-dir",   default=str(LOCAL_ROOT / "results" / "traces"))
    parser.add_argument("--analysis-dir", default=str(LOCAL_ROOT / "results" / "trace_analysis"))
    parser.add_argument("--decomp-dir",   default=str(LOCAL_ROOT / "results" / "sparse_decomp"))
    parser.add_argument("--output-dir",   default=str(LOCAL_ROOT / "figures"))
    main(parser.parse_args())
