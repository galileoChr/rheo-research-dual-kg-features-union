# Document-Logic Graphs for Explainable Medical AI

Research prototype for KG4Health 2026. The project explores how retrieved clinical text
can be compiled into auditable reasoning paths before an LLM writes an answer.

The current public demo focuses on `logic-from-text`: sentence-level document frames,
bridge edges, candidate document-logic chains, and a 3D graph inspector. It is intended to
show the "why" behind AI-generated clinical claims or prediction explanations as graph
paths over source text, not as opaque model attention.

**Live demo:** https://frontend-psi-five-63.vercel.app

**Repository:** https://github.com/galileoChr/rheo-research-dual-kg-features-union

## Core Idea

RAG retrieves passages. This system adds a graph layer over those passages:

```text
clinical document
-> sentence frames
-> bridge edges
-> document-logic chains
-> answer / prediction explanation contracts
-> LLM composition with provenance
```

The graph does not claim clinical truth by itself. It gives generated claims an auditable
intermediate object: source sentence, bridge reason, source sentence, and so on.

## Demo

Public deployment:

```text
https://frontend-psi-five-63.vercel.app
```

## Repository Layout

The active research surface is:

- `logic-from-text/` — document-logic extraction, frame/bridge/chain generation, query
  grounding, and patient-fact grounding.
- `frontend/` — public Vercel demo for inspecting document frames, bridge edges,
  candidate chains, and the 3D sentence graph.
- `DOC_GRAPH_TRIALS.md` — running experiment log for the document-logic work.
- `logic-from-text/results/` — generated local outputs; ignored by git except placeholders.

Earlier research tracks remain in the repository for provenance, but they are no longer
the main demo surface:

- `oc-lrt/` — earlier ontology/LLM residual-stream alignment experiments.
- `gm-vae/` — earlier SNOMED motif extraction and GM-VAE scaffolding.
- `backend/` and `modal_app/` — older demo and compute scaffolding.

For KG4Health and the current paper, read the repo as a **document-logic graph project**.
The old folders are context, not the front door.

Run locally:

```bash
cd frontend
yarn install
yarn dev
```

Open `http://localhost:5173`.

Build locally:

```bash
cd frontend
yarn build
```

Deploy from the frontend directory:

```bash
cd frontend
vercel
```

For production:

```bash
cd frontend
vercel --prod
```

## What To Inspect

- Select an article in the source selector.
- Inspect frame-role and bridge-type summaries.
- Use the 3D sentence bridge graph.
- Click a bridge to focus the graph on that connection.
- Click a sentence node to surface nearby bridges and dim unrelated context.
- Review candidate chains as document-level reasoning paths.

## Current Scope

This is a late-breaking research prototype. The current baseline is intentionally
transparent and rule-based. Its largest limitation is that bridge edges are heuristic:
they are candidate composition links, not semantic proof. Future work should add
vector-space bridge proposal, ontology normalization, chain-family deduplication, and
clinical guideline validation while preserving graph-path provenance.
