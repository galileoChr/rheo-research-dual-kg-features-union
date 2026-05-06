# Architecture: Layered Logic From Text

## Motivation

Knowledge graphs help clinical AI because they make relationships explicit, interpretable,
and reusable for multi-hop reasoning. But clinical documents do more than state clinical
facts. They define terms, cite prior work, report statistics, describe methods, explain
implementation gaps, and make recommendations.

If we force every sentence into a narrow clinical ontology edge, sparse documents appear
to have "no chains" even when they contain a coherent argument.

## Design Principle

Extract document logic before clinical ontology logic.

```text
Text -> frames -> bridge graph -> document logic chains -> clinical grounding
```

The system should preserve sparsity rather than hide it. A sparse clinical graph can still
contain a dense argument graph.

## Layers

### Layer 0: Text Structure

Passage, section, sentence, order, and local adjacency.

### Layer 1: Claim Frames

Each sentence becomes a frame with:

- rhetorical role: `background`, `evidence`, `method`, `result`, `recommendation`,
  `gap`, `definition`, `statement`
- anchors: recurring terms, tools, populations, outcomes, numeric findings
- source text and passage provenance

### Layer 2: Bridge Edges

These are attention-like edges. They do not assert a biomedical fact; they say two frames
are candidates for composition.

- `text_adjacency`: adjacent in the same section
- `shared_anchor`: same tool, outcome, population, disease, or intervention
- `role_supports`: evidence -> recommendation
- `role_produces`: method -> result
- `role_indicates`: result -> gap
- `role_motivates`: gap/background -> recommendation
- `lexical_attention`: high lexical overlap

### Layer 3: Logic Chains

Examples:

```text
background -> gap
method -> result -> gap
evidence -> recommendation
guideline -> tool -> clinician behavior -> implementation gap
```

### Layer 4: Clinical Grounding

Only after document logic exists do we ground anchors into SNOMED, DrugBank, guideline
classes, risk scores, outcomes, or other ontologies. This avoids losing non-clinical but
argument-critical frames such as "survey measured use" or "respondents reported barriers."

## Current Non-LLM Baseline

The first implementation uses rules only:

- cue words for roles
- anchor matching
- section adjacency
- shared anchors
- role transition edges
- lexical overlap

LLMs can later be added as optional modules for hard cases, but the baseline should remain
auditable and reproducible.
