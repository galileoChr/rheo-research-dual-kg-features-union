# OC-LRT — Ontology-Constrained Latent Reasoning Trace

Maps Gemma 2 9B residual stream activations to SNOMED CT clinical concepts via a
**Sparse Cross-Modal Autoencoder (SCM-AE)** with a frozen decoder. The goal is a
glass-box clinical AI: trace how the model moves from symptoms to a diagnosis in
terms of named SNOMED concepts, layer by layer.

See [RESEARCH_LOG.md](RESEARCH_LOG.md) for detailed findings, decisions, and next steps.

---

## Quick Start

```bash
cd oc-lrt/
pip install torch numpy pyyaml "google-genai" modal
modal setup        # authenticate with Modal
export GEMINI_API_KEY="your-key-here"
modal secret create huggingface-secret HF_TOKEN=hf_...
```

---

## Run Order (5k Connected Subgraph — current)

```bash
# 1. Build embedding strings
python snomed_strings.py --input snomed_5k.csv --output snomed_5k_strings.json

# 2. Generate Gemini embeddings (~8 min, 16 parallel workers)
python generate_embeddings.py \
  --input snomed_5k_strings.json \
  --output-dir embeddings_5k/

# 3. Upload to Modal volume
modal volume put oc-lrt-vol embeddings_5k/ /embeddings_5k/

# 4. Extract Gemma 2 9B activations (Modal A100, ~35 min)
modal run --detach modal_extract.py --strings-json snomed_5k_strings.json

# 5. Train SCM-AE (Modal A10G, ~40 min)
modal run --detach modal_train.py

# 6. Run Test A — SNOMED neighborhood geometry (local, no GPU)
modal volume get oc-lrt-vol extractions_5k/ extractions_5k/
python test_a_geometry.py \
  --extractions-dir extractions_5k/ \
  --embeddings-dir embeddings_5k/ \
  --snomed-csv snomed_5k.csv \
  --concept-index embeddings_5k/concept_index.json \
  --output-dir results/test_a_5k/

# 7. Run Test B — causal mediation (Modal A100)
modal run --detach test_b_mediation.py --strings-json snomed_5k_strings.json
```

---

## Dry Runs

```bash
python snomed_strings.py --input snomed_5k.csv --output snomed_5k_strings.json --dry-run
python generate_embeddings.py --input snomed_5k_strings.json --output-dir embeddings_5k/ --dry-run
modal run modal_extract.py --dry-run
python test_a_geometry.py \
  --extractions-dir extractions_5k/ --embeddings-dir embeddings_5k/ \
  --snomed-csv snomed_5k.csv --concept-index embeddings_5k/concept_index.json \
  --output-dir results/test_a_5k/ --dry-run
```

---

## SNOMED Subgraph

`snomed_5k.csv` is a connected clinical subgraph built by `scripts/extract_snomed_subgraph.py`.

| Semantic tag | Count | Role |
|---|---|---|
| disorder | 2,000 | Diagnosis targets |
| finding | 1,000 | Symptoms and signs |
| body structure | 1,000 | Finding-site bridges |
| morphologic abnormality | 500 | Tissue-change bridges |
| organism | 300 | Causative agents |
| substance | 200 | Drug/toxin agents |

60% of concepts have their `finding_site` target in-vocabulary (vs ~0% for the random 1k sample).
All 5,000 concepts have at least one relationship.

To regenerate from RF2 files:
```bash
python scripts/extract_snomed_subgraph.py --output oc-lrt/snomed_5k.csv --limit 5000
```

---

## Decision Thresholds

| Metric | Threshold | Outcome |
|---|---|---|
| SCM-AE top-5 accuracy | >= 60% | PROCEED_TO_PHASE_2 |
| SCM-AE top-5 accuracy | 30-60% | NEEDS_NONLINEAR_ENCODER |
| SCM-AE top-5 accuracy | < 30% | ALIGNMENT_INSUFFICIENT |
| Test A peak coherence | > 0.15 | NEIGHBORHOOD_SIGNAL_EXISTS |
| Test A peak coherence | 0.05-0.15 | WEAK_SIGNAL_INVESTIGATE_RELATIONS |
| Test A peak coherence | < 0.05 | NO_GEOMETRIC_STRUCTURE_FOUND |

---

## Current Status

| Run | Result | Root cause |
|---|---|---|
| Phase 1 SCM-AE (1k random) | ALIGNMENT_INSUFFICIENT (top-5 = 0.6%) | Disconnected vocabulary + wrong token position |
| Test A geometry (1k random) | NO_GEOMETRIC_STRUCTURE_FOUND (coherence = 0.003) | Only 0.5% parent terms in-vocabulary |
| Phase 1 Revised (5k subgraph) | Pending | Vocabulary connectivity fixed |

---

## Logs

All scripts write structured JSON to stderr. stdout is human-readable.

```bash
modal run modal_train.py 2>&1 >/dev/null | grep '"level":"RESULT"' | python3 -m json.tool
```
