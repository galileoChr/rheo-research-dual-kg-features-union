# GM-VAE Phase 0: SNOMED Motif Extraction

This folder validates whether SNOMED CT has reusable graph motifs worth learning before
building the GM-VAE model.

## Run

```bash
python gm-vae/build_snomed_graph.py --rf2-dir /path/to/SnomedCT_RF2/Snapshot/
python gm-vae/extract_motifs.py --min-support 50 --max-motif-size 3
python gm-vae/validate_motifs.py
```

For a faster smoke test of validation without random baselines:

```bash
python gm-vae/validate_motifs.py --skip-significance
```

All scripts read `config.yaml`; command-line arguments override config values.
Structured JSON logs go to stderr, and human summaries go to stdout.

## Outputs

- `data/snomed_graph.gpickle`
- `data/snomed_graph_stats.json`
- `data/motifs.json`
- `data/motif_summary.json`
- `data/motif_validation.txt`
- `data/motif_significance.json`
- `figures/motif_frequency_vs_complexity.png`

## Proceed Criteria

- Graph loads cleanly with >10k nodes and >20k edges.
- At least 100 motifs found at size 3.
- At least 30% of motifs have multiple edge types.
- At least 50 motifs have z-score > 3.0.
- Coverage > 0.5.
- Human review of top 20 motifs confirms clinical interpretability.
