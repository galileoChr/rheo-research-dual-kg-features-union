"""Parallelized assembly generation on Modal — splits SNOMED nodes across N workers."""

from __future__ import annotations

import json
import pickle
import random
from pathlib import Path

import modal

APP_NAME = "gm-vae-assemble"
VOLUME_NAME = "gm-vae-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("networkx==3.3", "numpy==1.26.4")
    .add_local_file(Path(__file__).with_name("generate_assemblies.py"), remote_path="/root/generate_assemblies.py")
    .add_local_file(Path(__file__).with_name("motif_matching.py"), remote_path="/root/motif_matching.py")
    .add_local_file(Path(__file__).with_name("gm_vae_utils.py"), remote_path="/root/gm_vae_utils.py")
)


@app.function(image=image, cpu=4, memory=8192, volumes={"/vol": vol}, timeout=3600)
def generate_chunk(node_chunk: list[str], chunk_id: int) -> list[dict]:
    import sys
    sys.path.insert(0, "/root")
    import pickle, json
    import networkx as nx
    from generate_assemblies import generate_assemblies

    print(f"[chunk {chunk_id}] loading graph...", flush=True)
    with open("/vol/data/snomed_graph.gpickle", "rb") as f:
        G = pickle.load(f)
    vocabulary = json.loads(Path("/vol/data/motif_vocabulary.json").read_text())

    print(f"[chunk {chunk_id}] generating assemblies for {len(node_chunk)} nodes...", flush=True)
    assemblies = generate_assemblies(
        G,
        vocabulary,
        node_list=node_chunk,
        max_assemblies=len(node_chunk),  # no cap per chunk — cap total after merge
    )
    print(f"[chunk {chunk_id}] done: {len(assemblies)} assemblies", flush=True)
    return assemblies


@app.function(volumes={"/vol": vol}, timeout=600)
def upload_graph_and_vocab():
    """Upload gpickle and vocab from local volume path — called once before workers."""
    print("Graph and vocab already on volume — nothing to do here.", flush=True)


@app.function(volumes={"/vol": vol}, timeout=600)
def merge_and_save(all_assemblies: list[dict], max_total: int = 50000, seed: int = 42) -> dict:
    import json, random
    from pathlib import Path

    rng = random.Random(seed)
    rng.shuffle(all_assemblies)
    assemblies = all_assemblies[:max_total]

    n = len(assemblies)
    train_end = int(n * 0.70)
    val_end = train_end + int(n * 0.15)
    train = assemblies[:train_end]
    val = assemblies[train_end:val_end]
    test = assemblies[val_end:]

    lengths = [len(a["sequence"]) for a in assemblies]
    coverages = [a["coverage"] for a in assemblies]
    stats = {
        "total_assemblies": n,
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "mean_sequence_length": sum(lengths) / max(1, len(lengths)),
        "mean_coverage": sum(coverages) / max(1, len(coverages)),
        "assemblies_with_coverage_above_0.5": sum(1 for c in coverages if c > 0.5),
        "max_sequence_length": max(lengths) if lengths else 0,
        "unique_motifs_used": len({s["motif_id"] for a in assemblies for s in a["sequence"]}),
    }

    data_dir = Path("/vol/data")
    (data_dir / "assemblies.json").write_text(json.dumps(assemblies))
    (data_dir / "assemblies_train.json").write_text(json.dumps(train))
    (data_dir / "assemblies_val.json").write_text(json.dumps(val))
    (data_dir / "assemblies_test.json").write_text(json.dumps(test))
    (data_dir / "assembly_stats.json").write_text(json.dumps(stats, indent=2))

    # Invalidate cached tensors so training re-tensorizes from new data
    for f in ["train_tensors.pt", "val_tensors.pt"]:
        p = data_dir / f
        if p.exists():
            p.unlink()

    vol.commit()
    print(json.dumps(stats, indent=2), flush=True)
    return stats


@app.function(image=image, cpu=2, memory=4096, volumes={"/vol": vol}, timeout=600)
def get_node_chunks(n_workers: int) -> list[list[str]]:
    import pickle, random
    with open("/vol/data/snomed_graph.gpickle", "rb") as f:
        G = pickle.load(f)
    candidates = [n for n in G.nodes() if G.degree(n) >= 3]
    random.Random(42).shuffle(candidates)
    print(f"Candidate nodes (degree >= 3): {len(candidates):,}", flush=True)
    chunk_size = (len(candidates) + n_workers - 1) // n_workers
    return [candidates[i:i + chunk_size] for i in range(0, len(candidates), chunk_size)]


@app.local_entrypoint()
def main(n_workers: int = 20):
    print(f"Getting node chunks from Modal (n_workers={n_workers})...")
    chunks = get_node_chunks.remote(n_workers)
    print(f"Spawning {len(chunks)} workers, ~{len(chunks[0]):,} nodes each...")

    results = list(generate_chunk.starmap([(chunk, i) for i, chunk in enumerate(chunks)]))

    all_assemblies = [a for chunk_result in results for a in chunk_result]
    print(f"Total assemblies before cap: {len(all_assemblies):,}")

    stats = merge_and_save.remote(all_assemblies)
    print("Done.")
    print(json.dumps(stats, indent=2))
