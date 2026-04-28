# OC-LRT Research Log

## Vision

Build a "glass box" clinical AI: given a symptom description, trace *how* Gemma 2 9B arrives
at a diagnosis in terms of SNOMED CT concepts — not just what it predicts, but which clinical
concepts activated at which layer, and how they chain together into a reasoning path.

The core hypothesis: the model's residual stream at intermediate layers encodes structured
clinical knowledge that can be decomposed into sparse combinations of SNOMED concepts.

---

## Architecture: SCM-AE

**Sparse Cross-Modal Autoencoder** with a frozen decoder.

```
Residual stream h ∈ R^3584
       ↓
  Encoder: Linear(3584 → N) + ReLU
       ↓
  Activations a ∈ R^N  (sparse — most entries zero)
       ↓
  Decoder: frozen SNOMED embedding matrix D ∈ R^(N × 3072)
       ↓
  Reconstruction: a @ D ≈ proj(h)
```

- The decoder `D` is the Gemini Embedding 2 representation of each SNOMED concept string.
- Only the encoder is trained — the decoder stays fixed.
- Sparsity via L1 penalty on activations: `loss = cosine_loss(reconstruction, target) + λ * L1(a)`
- The trained encoder maps any hidden state to a sparse set of SNOMED concepts.

Why frozen decoder: it forces the encoder to "speak SNOMED." Any reconstruction must be
expressible as a weighted sum of concept embeddings — so the activations are literally concept
weights, not arbitrary features.

---

## Models and Tools

| Component | Choice | Why |
|---|---|---|
| LLM | Gemma 2 9B (`google/gemma-2-9b`) | Open weights, 42 transformer layers, clinical benchmarks |
| Embedding model | Gemini Embedding 2 (`gemini-embedding-2`, dim=3072) | High-quality semantic embeddings, affordable API |
| Compute | Modal (A100-40GB for extraction, A10G for training) | Pay-per-use GPU, no idle costs |
| Ontology | SNOMED CT International RF2 (April 2026 release) | 380k active concepts, rich clinical relationships |
| Layers probed | 20, 22, 24, 26, 28, 30 | Mid-to-late layers where clinical abstraction is expected |

---

## Phase 1: Random 1k Sample — What We Learned

### What we did
- Randomly sampled 1,000 concepts from SNOMED (no semantic filtering)
- Generated Gemini Embedding 2 representations in two formats:
  - **Structured**: `"Pneumonia. IS-A: Disorder of lung. FINDING-SITE: Lung structure."`
  - **Clinical**: `"The patient may have pneumonia, a type of lung disorder. Typically affecting the lung structure."`
- Extracted Gemma 2 9B residual stream at layers 20–30 (last token position) for 1k clinical prompts
- Trained SCM-AE encoder with cosine similarity loss + L1 penalty, 5 lambda values × 6 layers × 2 formats

### Results

| Config | Top-1 | Top-5 | Top-10 | Mean L0 |
|---|---|---|---|---|
| Best (layer 20, structured, λ=0.03) | 0.1% | 0.6% | 1.1% | 14.96 |
| All 12 configs | ~0.1% | ~0.5-0.6% | ~1.0-1.1% | 9–34 |

**Recommendation: ALIGNMENT_INSUFFICIENT** (random chance would give 0.1% top-1, 0.5% top-5 for 1k concepts)

### Test A: SNOMED Neighborhood Geometry
Measured whether ontological neighbors cluster together in residual stream space.

- Peak coherence: **0.003** (threshold for signal: 0.05)
- n_concepts_scored: only 269 of 1000 (the rest had zero in-vocabulary neighbors)
- IS-A coherence: 0.0 (no in-vocabulary parent-child pairs)
- finding_site coherence: 0.0 (no body structure concepts in vocabulary)

Root cause: **disconnected vocabulary.** Only 8 of 1,646 parent terms were in our 1,000-concept
vocabulary (0.5%). The random sample included 209 organisms, 159 procedures, 128 substances —
concepts that share no SNOMED relationships with each other. The graph was a forest of isolated
nodes.

### Why training accuracy was at random chance

Three compounding problems:

1. **Wrong extraction position.** Last token of `"The attending physician suspects pneumonia."` is
   the prediction state — what comes *after* pneumonia. It doesn't encode the concept "pneumonia"
   itself; it encodes the model's expectation of the next word.

2. **Disconnected vocabulary.** With no in-vocabulary neighbors, the cosine reconstruction loss
   could be satisfied by activating *any* combination of concepts — the encoder learned nothing
   about clinical structure.

3. **Scale mismatch (fixed).** Residual stream values range ±50; Gemini embeddings are ±1.
   MSE loss initially produced NaN. Fixed by switching to cosine similarity loss + L2 normalization
   of residual stream rows.

---

## Phase 1 Revised: Connected 5k Subgraph

### The core insight
SNOMED symptoms ARE concepts — "Cough (finding)", "Fever (finding)", "Dyspnea (finding)" all
have SCTIDs and relationships. The symptom→diagnosis path exists in the graph:

```
Cough (finding) ──finding_site──→ Lung structure
Pneumonia (disorder) ──finding_site──→ Lung structure
Streptococcus pneumoniae (organism) ←──causative_agent── Pneumonia
```

We don't need symptoms and diagnoses to be directly connected. The *shared finding_site* is the
bridge. If the model's residual stream encodes "lung structure" when processing a cough symptom,
and also encodes "lung structure" when processing a pneumonia prompt, we can detect that
proximity — and that's the geometry test.

The problem with the 1k sample: no body structures, no morphologies, no organisms in the
vocabulary. Every bridge concept was missing.

### New approach: connected subgraph extraction

Algorithm in `scripts/extract_snomed_subgraph.py`:

1. **Seed**: All 86,602 disorders with ≥1 clinical attribute (finding_site, morphology, or causative_agent).
2. **1-hop expand**: Include every relationship target of seed disorders (pulls in body structures,
   morphologies, organisms, parent disorders).
3. **Reverse expand**: Include findings whose finding_site overlaps with any seed's finding_site
   (pulls in symptom/sign concepts sharing anatomy with disorders).
4. **Per-tag cap**: Fill 5,000 slots with enforced proportions:

| Semantic tag | Count | Role in reasoning chain |
|---|---|---|
| disorder | 2,000 | Diagnosis targets |
| finding | 1,000 | Symptoms and signs |
| body structure | 1,000 | Bridge: shared anatomy |
| morphologic abnormality | 500 | Bridge: tissue changes |
| organism | 300 | Causative agents |
| substance | 200 | Drug/toxin agents |

### Connectivity improvement

| Metric | 1k random | 5k subgraph |
|---|---|---|
| In-vocabulary parent coverage | 0.5% | 6.4% |
| finding_site in-vocabulary | ~0% | 60% |
| morphology in-vocabulary | ~0% | 42% |
| Concepts with zero relationships | many | 0 (100% have ≥1 rel) |

The finding_site coverage going from ~0% to 60% is the critical change. That's the primary
signal channel for Test A and the bridge that lets symptom concepts relate to diagnosis concepts.

---

## Technical Fixes Applied

### NaN in bfloat16 extraction
Gemma 2 9B uses bfloat16 internally. Converting to float32 without clamping produces Inf values
that propagate through L2 normalization to NaN. Fix in `modal_extract.py`:
```python
last_tok = last_tok.float()
last_tok = torch.nan_to_num(last_tok, nan=0.0, posinf=1e4, neginf=-1e4)
last_tok = last_tok.clamp(-1e4, 1e4)
```

### Gemini API batch shape bug
`client.models.embed_content(contents=[list of texts])` returns exactly 1 embedding regardless
of list length. Must call once per text. Fixed in `generate_embeddings.py` with `embed_one()`
per string, now parallelized with 16 threads (~8 min for 10k texts vs ~80 min serial).

### MSE loss → cosine similarity loss
Residual stream vectors have norm ~50; Gemini embeddings have norm ~1. MSE(h_proj, reconstruction)
= ~2500 per sample with gradients dominated by scale, not direction. Switched to:
```python
cos_loss = (1 - (normalize(target) * normalize(recon)).sum(dim=-1)).mean()
```
Plus L2-normalize residual stream rows before training.

### Modal image caching
`modal.Mount` (removed in Modal 1.2.6) → switched to fully inlined training code in
`modal_train.py` with no external file dependencies.

---

## Refined Vision: Concept Monitor, Not Circuit Tracer

### Why we're NOT doing circuit tracing

The Anthropic-style circuit trace (Figure 30 in their Haiku interpretability paper) requires:
1. A prompt engineered to produce a **single output token**
2. Tracing backwards from that one token through the residual stream
3. A circuit simple enough to be visualizable

This is too constrained for clinical use. A clinician asks "what's the differential and what
would you rule out first?" — the model produces a paragraph, not one word. Circuit tracing
has no clean anchor to work backwards from in that case. The approach forces artificial,
unrealistic prompts that don't reflect how clinical AI is actually used.

### What OC-LRT does instead: real-time concept monitoring

Instead of tracing backwards from one output token, OC-LRT **reads the residual stream
forward** across every layer and every generated token, asking at each point:

> "Which SNOMED concepts are active in the model's representation right now?"

This works for:
- Multi-token responses (paragraphs, differentials)
- Multi-turn conversations (follow-up questions, clarifications)
- Any prompt structure — no special engineering required

The output is a concept activation timeline across the full response:

```
Token 1: [Pneumonia ↑, Hypoxia ↑, PE considered]
Token 2: [Pneumonia ↑↑, PE ↓, Antibiotic tx emerging]
Token 3: [Pneumonia ↑↑↑, Amoxicillin ↑, resolved concept: PE]
```

A clinician reading this can see exactly which medical concepts the model drew on, in what
order, and when it committed to a path or abandoned an alternative. No ML knowledge required —
it speaks SNOMED, which clinicians already know.

### Inference architecture

At inference time, 6 lightweight SCM-AE encoders hook into Gemma's residual stream:

```
Input → Gemma layer 1 → ··· → layer 20 ──→ SCM-AE₂₀ → concept map
                              → layer 22 ──→ SCM-AE₂₂ → concept map
                              → layer 24 ──→ SCM-AE₂₄ → concept map
                              → layer 26 ──→ SCM-AE₂₆ → concept map  ← best signal
                              → layer 28 ──→ SCM-AE₂₈ → concept map
                              → layer 30 ──→ SCM-AE₃₀ → concept map
                              → output token (Gemma unmodified)
```

Key properties:
- **Gemma is completely unmodified** — hooks read the residual stream, never write to it
- **One encoder per layer**, all sharing the same frozen SNOMED decoder matrix D
  → concept IDs are consistent across layers (concept 47 = Pneumonia at layer 20 AND 26)
- **SCM-AE encoders are tiny** (3584→4096→5000 = ~36M params vs Gemma's 9B)
  → overhead per token per layer is negligible
- **Runs on every generated token** → you get the full reasoning timeline, not just one point

The "trace" is the emergence curve: when did Pneumonia first exceed threshold? When did
Pulmonary Embolism activate and then fade? Which concepts were co-active (suggesting the
model saw a relationship between them)?

### Why one layer isn't enough

Layer 26 is the proof of concept — it's where we're proving the SCM-AE can work at all.
But the clinical insight comes from the **delta across layers**:
- Concept appears early (layer 20): model recognized it from surface features
- Concept appears late (layer 28): model inferred it through multi-step reasoning
- Concept appears then disappears: model considered and rejected it
- Concept strengthens monotonically: high-confidence path

A single-layer probe gives you "what did the model know." Multi-layer probing gives you
"how did the model think." That's the difference between a lookup and a trace.

---

## Phase 2: Two-Stage SNOMED Decomposition (2026-04-28)

### What changed

All SCM-AE training results (Trials 1–9) were invalidated by an extraction bug: only 133 of
5000 concepts had real hidden states (left-padding + SDPA NaN in batched Gemma 2 inference).
See TRIALS.md "CRITICAL: Extraction Bug" for full details.

The architecture was also redesigned: instead of training a sparse autoencoder with a frozen
SNOMED decoder, we now use a two-stage pipeline:

```
Stage 1 — Linear projection (lstsq):
  H_n (5000 × 3584)  ──W──→  V_n (5000 × 3072) ≈ D_n (SNOMED embeddings)

Stage 2 — OMP sparse decomposition:
  V_i ≈ D_n.T @ c_i   where c_i is k-sparse
  Active concepts = nonzero indices of c_i
```

This avoids training entirely for Stage 1 (analytically solves for W) and uses OMP for
Stage 2 (exact, interpretable, no training required).

### Results (corrected extraction, Trial 10+11)

**Extraction quality**: 5000/5000 non-zero rows across all 6 layers, norm_mean 185–385 (grows
with layer depth, consistent with Gemma 2's residual stream growth pattern).

**Linear projection**:
- Full-fit cos_sim ≈ 0.988 across all layers (in-sample; analytically expected)
- **5-fold CV cos_sim = 0.557** at layer 26 (held-out generalization signal)

**OMP sparse decomposition** (layer 26, 5-fold CV):

| k | OMP top-1 | OMP top-5 | Recon error |
|---|---|---|---|
| 3 | 1.32% | 1.80% | 0.489 |
| 10 | 1.18% | 1.94% | 0.384 |
| 20 | 1.14% | 1.94% | 0.306 |

Random chance = 0.02% top-1 / 0.10% top-5. **OMP top-1 is ~66× above chance.**

Cosine top-5 = 14.7%: the target SNOMED concept is among the 5 nearest neighbors of the
projected vector for 14.7% of held-out concepts. This is the upper bound on OMP top-5.

### Gap analysis: why OMP top-1 is 1.3% when CV cos_sim is 0.557

The W projection generalizes at moderate quality (cos_sim=0.557). But OMP has an additional
requirement: the projected vector must be reconstructible as a **sparse** linear combination of
SNOMED embeddings. The SNOMED embedding space is near-collinear (ontologically similar concepts
have near-identical embeddings), so OMP often spreads weight across a cluster of related concepts
rather than concentrating it on the exact target.

The metric gap is informative, not a failure:
- cos_sim=0.557 → W places the projected vector in the right neighborhood
- OMP top-1=1.3% → within that neighborhood, exact recovery is hard due to near-collinearity
- Cosine top-5=14.7% → the right neighborhood contains the target 14.7% of the time

### Reasoning traces — caveat

Multi-layer traces using full-dataset W matrices (in-sample) show 95% emergence at layer 20 —
an artifact of in-sample optimization, not evidence of early encoding. For valid traces, W
must be fold-specific (as in sparse_decompose.py). Precursor ontological overlap = 0.0,
meaning early-layer OMP active concepts are not IS-A ancestors or direct relations of the target.

---

## Current Architecture

The SCM-AE is retired. Current pipeline:

```
Isolation prompt → Gemma 2 9B (eager attn) → H[layer] ∈ R^3584
    ↓
W = lstsq(H_n, D_n)   [per-layer, fitted on all 5000 concepts]
    ↓
V = H @ W ∈ R^3072   [projected to SNOMED embedding space]
    ↓
OMP(V, D_n, k=10)   [sparse decompose into k SNOMED concepts]
    ↓
Active concept set + weights
```

At evaluation: 5-fold CV with fold-specific W matrices to avoid in-sample inflation.

---

## Next Steps

1. **Contrastive W**: Replace lstsq with NTXent/triplet loss to optimize W directly for
   concept recovery rather than reconstruction quality. Expect OMP top-1 to improve beyond 1.3%.

2. **Named-prompt extraction**: Re-run `modal run modal_extract.py` (without `--isolation`) to
   get corrected named-prompt activations. Compare OMP accuracy between named and isolation
   prompts — named prompts should be easier (target concept is explicit).

3. **Cross-layer trace (CV-correct)**: Modify `reasoning_traces.py` to use fold-specific W
   matrices. Run multi-layer OMP in truly held-out mode to get valid per-layer traces.

4. **GemmaScope SAE features**: Map pre-decomposed SAE sparse features → SNOMED instead of
   raw hidden states → SNOMED. Avoids the near-collinearity problem in OMP.

5. **Visualize**: Run `python3 visualize_traces.py` once CV-correct traces are available.

---

## File Map

```
oc-lrt/
├── snomed_strings.py           — build embedding strings from SNOMED CSV
├── generate_embeddings.py      — Gemini Embedding API, parallelized
├── modal_extract.py            — Gemma 2 9B hidden state extraction (Modal A100)
│                                 FIXED: seq_lens + attn_implementation="eager"
├── fit_projection.py           — lstsq W per layer + 5-fold CV W matrices
├── sparse_decompose.py         — OMP sweep k=[3,5,10,15,20], 5-fold CV evaluation
├── reasoning_traces.py         — per-concept multi-layer OMP traces + precursor analysis
├── visualize_traces.py         — publication figures (heatmap, emergence, recon, flow)
├── modal_train.py              — SCM-AE training (deprecated — results invalidated)
├── test_a_geometry.py          — SNOMED neighborhood geometry (deprecated)
├── test_b_mediation.py         — causal mediation test (Modal A100)
├── distinguishability.py       — per-concept SNOMED relation uniqueness score
├── stratified_accuracy.py      — retrieval accuracy stratified by distinguishability
├── embeddings_5k/              — Gemini Embedding 2 for 5k concepts (clinical format)
├── extractions_5k_iso/         — corrected isolation extractions, layers 20–30
├── models/                     — W_layer_{20-30}.npy, W_fold_{0-4}.npy, W_full.npy
└── results/
    ├── sparse_decomp/          — accuracy_by_k.json, coherence_by_k.json, decomposition_k*.json
    ├── traces/                 — traces.json (5000 concepts × 6 layers, in-sample W)
    └── trace_analysis/         — emergence_distribution.json, precursor_analysis.json, etc.

scripts/
├── extract_snomed_enriched.py  — random N-concept extraction from RF2
└── extract_snomed_subgraph.py  — connected clinical subgraph from RF2 (current)
```
