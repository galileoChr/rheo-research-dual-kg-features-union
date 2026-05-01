# GM-VAE Experiment Trials Log

All runs in chronological order. Each trial includes the exact config, raw numbers,
what broke, what we learned, and what changed for the next trial.

---

## Trial 0 — Phase 0 Scaffold
**Date**: 2026-05-01  
**Script**: `gm-vae/build_snomed_graph.py`, `gm-vae/extract_motifs.py`, `gm-vae/validate_motifs.py`  
**Config**: `config.yaml` defaults; RF2 path must be supplied locally via `--rf2-dir` or config edit.  

### Raw numbers
Not run against full RF2 yet in this scaffold step.

### What broke
No RF2 execution attempted yet; this entry records the branch and script scaffold.

### What we learned
Phase 0 can be structured around a source-agnostic `KnowledgeGraphLoader` plus a reusable
`KnowledgeGraphBuilder`, so future KEGG/Reactome/DrugBank loaders can feed the same motif
pipeline.

### What changed
Added graph construction, motif enumeration, validation/reporting, config, and tests for
the GM-VAE direction. No VAE model code added.

---

## Trial 1 — Full SNOMED Graph Build + Motif Enumeration
**Date**: 2026-05-01  
**Script**: `gm-vae/build_snomed_graph.py`, `gm-vae/extract_motifs.py`, `gm-vae/validate_motifs.py`  
**Data**: `SNOMED-CT/SnomedCT_InternationalRF2_PRODUCTION_20260401T120000Z/Snapshot/`  
**Config**: `min_support=50`, `max_motif_size=3`, `method=enumeration`  

### Raw numbers
Graph build:

| Metric | Value |
|---|---:|
| Nodes | 379,986 |
| Edges | 1,276,125 |
| Weakly connected components | 1 |
| Strongly connected components | 379,986 |
| Density | 0.00000884 |

Top edge types:

| Edge type | Count |
|---|---:|
| IS_A | 631,072 |
| FINDING_SITE | 106,097 |
| ASSOCIATED_MORPHOLOGY | 74,297 |
| METHOD | 64,795 |
| INTERPRETS | 41,075 |
| PROCEDURE_SITE_DIRECT | 35,331 |
| LATERALITY | 25,901 |
| PATHOLOGICAL_PROCESS | 23,485 |
| HAS_ACTIVE_INGREDIENT | 21,366 |
| HAS_INTERPRETATION | 19,085 |

Motif extraction:

| Metric | Value |
|---|---:|
| Total motifs | 3,171 |
| Size-2 motifs | 200 |
| Size-3 motifs | 2,971 |
| Coverage | 0.9984633166813596 |
| Pure IS-A motifs | 280 |
| Multi-relation motifs | 2,423 |

Validation smoke test:

| Metric | Value |
|---|---:|
| Random baseline graphs | 1 |
| Motifs with z-score > 3.0 | 3,104 |

### What broke
1. The real RF2 description filename is `sct2_Description_Snapshot-en_INT_20260401.txt`,
   so the original `sct2_Description_Snapshot_*.txt` glob missed it. The loader now uses
   `sct2_Description_Snapshot*.txt`.
2. Naive 3-node star enumeration over all neighbor pairs was too slow on high-degree
   ontology hubs. The extractor now groups arms by `(direction, edge_type, semantic_tag)`
   and counts combinations exactly.
3. Matplotlib tried to write its font cache under the home directory. Validation now sets
   `MPLCONFIGDIR=/tmp/matplotlib` and uses the `Agg` backend.

### What we learned
SNOMED CT has abundant recurring graph structure at motif size 3. The initial proceed
criteria for graph size, motif count, non-IS-A motifs, and coverage are met. The top motifs
are currently dominated by high-frequency shared-attribute stars such as many concepts
sharing the same `LATERALITY`, `PATHOLOGICAL_PROCESS`, `METHOD`, or `FINDING_SITE` target.
These are meaningful ontology regularities, but not all are equally useful as clinical
reasoning building blocks.

### What changed
Kept the source-agnostic loader/builder architecture, switched motif enumeration to grouped
exact counting, generated full graph/motif outputs locally, and added a validation report
plus plot generation. The full 100-random-graph significance run remains to be done; Modal
is the right place for that compute.

---

## Trial 2 — Phase 1 Scaffold + Curation Smoke Run
**Date**: 2026-05-01  
**Script**: `gm-vae/curate_motifs.py`, `gm-vae/generate_assemblies.py`,
`gm-vae/prepare_vae_data.py`, `gm-vae/evaluate.py`  
**Data**: Phase 0 SNOMED graph and motif outputs  
**Config**: `hub_degree_threshold=1000`, `target_max_motifs=1500`, `keep_pure_isa=20`,
`max_assemblies=10` for assembly smoke test only  

### Raw numbers
Motif curation:

| Metric | Value |
|---|---:|
| Raw motifs | 3,171 |
| After hierarchy filter | 2,911 |
| After hub filter | 2,122 |
| Final vocabulary size | 1,500 |
| Edge types represented | 92 |

Assembly smoke test:

| Metric | Value |
|---|---:|
| Assemblies | 10 |
| Train / val / test | 7 / 1 / 2 |
| Mean sequence length | 24.5 |
| Mean coverage | 0.8205 |

Modal training smoke test:

| Metric | Value |
|---|---:|
| Dataset | 100 assemblies |
| Epochs | 5 |
| Batch size | 16 |
| Epoch 1 train loss | 8.9078 |
| Epoch 5 train loss | 5.2744 |
| Epoch 5 val loss | 5.2675 |
| Epoch 5 motif accuracy | 0.4022 |
| Epoch 5 anchor accuracy | 0.3956 |

Text-to-graph real SNOMED smoke test:

| Input | Entities | Partial graph |
|---|---|---:|
| `Patient with pneumonia affecting the lungs` | Pneumonia; Lung structure | 930 nodes / 2,294 edges |

### What broke
1. The first Modal run failed because `prepare_vae_data.py` imported `gm_vae_utils.py`,
   but the training image only mounted the model and prep files. Fixed by mounting
   `gm_vae_utils.py`.
2. The second Modal run hit a CUDA embedding index assert because anchor indices could
   exceed the configured sequence window when an assembly placed many unique nodes. Fixed
   by mapping out-of-window anchors to the anchor pad index.
3. The first real-graph text-to-graph run was too slow because fuzzy matching scanned all
   SNOMED terms for every phrase. Fixed by adding exact normalized lookup, first-token
   candidate buckets, stopword filtering, and a lung/lungs canonical mapping.
4. The torch-dependent motif encoder and tensor-prep tests are skipped in the current
   local venv because PyTorch is not installed there yet. Modal training verifies the
   torch path remotely.

### What we learned
The Phase 1 path is wired through Modal for a small training run: raw motifs can be curated
into a target-size vocabulary, ego graphs can be decomposed into motif attachment sequences,
assemblies can be tensorized remotely, and the GM-VAE training loop decreases loss on a
smoke dataset. The 100-assembly / 5-epoch run is not a scientific result; it is only a
training-system check before the full assembly generation and full training run.

### What changed
Added motif vocabulary curation, shared motif matching, greedy assembly generation, tensor
preparation for VAE training, manual R-GCN motif encoder, GM-VAE model definition, Modal
training scaffold, text-to-graph module, evaluation scaffold, and tests for assembly
generation, motif encoding, and text-to-graph.
Downloaded the Modal `best_model.pt` checkpoint from the smoke run into `gm-vae/models/`
for local evaluation scaffolding.
