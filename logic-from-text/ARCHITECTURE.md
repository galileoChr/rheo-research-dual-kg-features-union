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
question -> query frame
trusted text -> frames -> bridge graph -> document logic chains
query frame + chains -> grounded answer contract -> LLM composition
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

### Layer 5: Question/Input Grounding

A clinician question is converted into a `query frame` before the LLM answers. The query
frame contains:

- normalized anchors from the question
- discovered question phrases such as `heart failure management`
- intent hints such as `why`, `recommendation`, `evidence`, `risk`, or `how`
- any numbers mentioned in the question

The query frame is matched against document frames and document-logic chains. The output is
an **answer contract**, not a final answer. It tells the LLM what it is allowed to use:

```text
question:
  Why might GPs avoid using AF thromboprophylaxis guidelines and risk stratification tools?

query frame:
  anchors = [af, gps, thromboprophylaxis, risk stratification tools]
  intents = [why, risk]

matched chain:
  method -> result -> method -> result -> gap

answer contract:
  status = grounded_candidate
  must_cite_frames = [f0026, f0062, f0028, f0056, f0061]
  bridge_reasons = [gps, risk stratification tools, af/risk/thromboprophylaxis/tools]
```

This separates responsibilities:

- the graph layer finds the evidence path
- the LLM writes a readable answer from that path
- the checker rejects claims that cannot be mapped back to frame IDs and bridge reasons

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

## LLM Placement

The LLM should not be trusted to invent the grounding path. Its safe role is composition:

```text
clinician question
  -> query frame
  -> retrieve trusted documents if needed
  -> build/match document-logic graph
  -> produce answer contract with frame IDs and bridge reasons
  -> LLM drafts answer using only the contract
  -> verifier checks every generated claim against the contract
```

If no document or trusted source is available, the system should return `unverified` or
retrieve sources first. A grounded answer requires a grounding substrate.
