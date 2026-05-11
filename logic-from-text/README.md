# Document-Logic Graphs for Explainable Medical AI

This is the active research track for the repository and KG4Health submission. Earlier
GM-VAE and OC-LRT folders remain as provenance, but the current project surface is the
document-logic graph pipeline and frontend demo.

The goal is to turn clinical and scientific text into **layered, auditable reasoning
graphs**. Unlike a pure clinical ontology graph, this system does not assume every useful
chain is `symptom -> condition -> treatment`. Clinical documents also contain evidence,
definitions, methods, statistics, recommendations, caveats, and implementation gaps.

## Core Idea

Knowledge graphs are useful because they make relationships explicit and interpretable.
For clinical AI, the interesting object is not only a retrieved passage, but a traceable
reasoning chain:

```text
evidence -> interpretation -> recommendation
guideline -> tool -> clinician behavior -> implementation gap
risk factor -> risk estimate -> treatment decision
```

This package starts with a non-LLM baseline:

1. Split text into sentence-level frames.
2. Assign each frame a rhetorical role.
3. Extract lightweight anchors such as clinical terms, tools, populations, outcomes, and
   numeric findings.
4. Add bridge edges between frames using shared anchors, section adjacency, rhetorical
   transitions, and lexical overlap.
5. Search the layered graph for document-logic chains.

LLMs can later be added as optional modules, but the baseline should work from first
principles and produce auditable intermediate files.

## Quick Run

```bash
python logic-from-text/run_logic_pipeline.py \
  --input gm-vae/data/docs/pastori2022_afib_passages.json \
  --output-dir logic-from-text/results/pastori2022_afib
```

For longer runs on macOS, keep the machine awake while the command is active:

```bash
caffeinate -dimsu python logic-from-text/run_all_logic.py
```

Outputs:

- `frames.json`
- `logic_graph.json`
- `logic_chains.json`
- `logic_summary.json`

Ground a clinician-style question against those outputs:

```bash
python logic-from-text/run_query.py \
  --results-dir logic-from-text/results/pastori2022_afib \
  --question "Why might GPs avoid using AF thromboprophylaxis guidelines and risk stratification tools?" \
  --output logic-from-text/results/pastori2022_afib/query_grounding_af_guidelines.json
```

The query layer returns a `query_frame`, matched document frames, ranked supporting chains,
and an answer contract. The contract is the object an LLM should receive for answer
composition; it lists the source frame IDs and bridge reasons the answer is allowed to use.

Build a patient-fact prediction context:

```bash
python logic-from-text/run_patient.py \
  --results-dir logic-from-text/results/pastori2022_afib \
  --patient "78-year-old patient with atrial fibrillation, hypertension, and prior stroke. No active bleeding." \
  --question "Should anticoagulation or thromboprophylaxis be considered for this AF patient?" \
  --output logic-from-text/results/pastori2022_afib/patient_grounding_af_anticoagulation.json
```

The patient layer extracts patient facts, builds a small patient graph, identifies a
prediction target, and asks the document-logic graph for supporting chains. Its output is a
prediction explanation contract, not a final clinical decision.

## Why This Exists

The older document graph pipeline produced zero chains for some real clinical articles
because triples were sparse and did not share exact SNOMED-linked entity nodes. That is a
real limitation: survey/review articles often express argument structure rather than direct
clinical causal structure.

This system adds document-level bridge edges so that sparse graphs can still expose logic
without hallucinating biomedical relations.
