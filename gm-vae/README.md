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

## Phase 1 Run Order

```bash
python gm-vae/curate_motifs.py --config config.yaml
python -m pytest tests/test_motif_encoder.py -v
python gm-vae/generate_assemblies.py --config config.yaml
python gm-vae/prepare_vae_data.py --config config.yaml
modal run gm-vae/train_vae.py
python -m pytest tests/test_text_to_graph.py -v
python gm-vae/evaluate.py --config config.yaml --checkpoint gm-vae/models/best_model.pt
```

The full assembly generation pass can take a while on the complete SNOMED graph. Use
`--max-assemblies 100` for smoke tests before launching the full run.

## Outputs

- `data/snomed_graph.gpickle`
- `data/snomed_graph_stats.json`
- `data/motifs.json`
- `data/motif_summary.json`
- `data/motif_validation.txt`
- `data/motif_significance.json`
- `figures/motif_frequency_vs_complexity.png`
- `data/motif_vocabulary.json`
- `data/assemblies_train.json`
- `data/assemblies_val.json`
- `data/assemblies_test.json`
- `results/evaluation_results.json`

## Proceed Criteria

- Graph loads cleanly with >10k nodes and >20k edges.
- At least 100 motifs found at size 3.
- At least 30% of motifs have multiple edge types.
- At least 50 motifs have z-score > 3.0.
- Coverage > 0.5.
- Human review of top 20 motifs confirms clinical interpretability.

## Phase 1 Status

The Phase 1 code includes motif curation, R-GCN motif encoding, greedy assembly sequence
generation, a GM-VAE model scaffold, a Modal training entrypoint, text-to-graph conversion,
and evaluation metric scaffolding. The model has not been trained yet.
