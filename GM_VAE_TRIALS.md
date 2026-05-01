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
