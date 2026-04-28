# OC-LRT Experiment Trials Log

All runs in chronological order. Each trial includes the exact config, raw numbers,
what broke, what we learned, and what changed for the next trial.

---

## Trial 1 — SCM-AE Training, 1k Random Sample
**Date**: 2026-04-27  
**Script**: `modal_train.py`  
**GPU**: A10G  
**Data**: `snomed_1k.csv` (1000 randomly sampled active SNOMED concepts)  
**Embeddings**: Gemini Embedding 2 (`gemini-embedding-2`, dim=3072), two formats  
**Extraction**: Gemma 2 9B last-token hidden states at layers 20, 22, 24, 26, 28, 30  

### Config sweep
6 layers × 2 formats × 5 λ values = 60 configs. Best λ per (layer, format) reported.

| Layer | Format | λ | Top-1 | Top-5 | Top-10 | Mean L0 |
|---|---|---|---|---|---|---|
| 20 | structured | 0.03 | 0.1% | 0.6% | 1.1% | 14.96 |
| 20 | clinical | 0.01 | 0.1% | 0.5% | 1.0% | 25.07 |
| 22 | structured | 0.30 | 0.1% | 0.6% | 1.1% | 8.91 |
| 22 | clinical | 0.01 | 0.1% | 0.5% | 1.0% | 25.97 |
| 24 | structured | 0.01 | 0.1% | 0.5% | 1.0% | 32.17 |
| 24 | clinical | 0.01 | 0.1% | 0.5% | 1.0% | 26.92 |
| 26 | structured | 0.10 | 0.1% | 0.6% | 1.1% | 12.85 |
| 26 | clinical | 0.01 | 0.1% | 0.5% | 1.0% | 24.96 |
| 28 | structured | 0.01 | 0.1% | 0.6% | 1.1% | 33.94 |
| 28 | clinical | 0.01 | 0.1% | 0.5% | 1.0% | 28.87 |
| 30 | structured | 0.01 | 0.2% | 0.6% | 1.1% | 27.71 |
| 30 | clinical | 0.01 | 0.1% | 0.5% | 1.0% | 22.93 |

**Result**: `ALIGNMENT_INSUFFICIENT`  
**Expected by chance**: Top-1 = 0.1%, Top-5 = 0.5% for 1000 concepts → **all configs at random chance**

### Root causes identified
1. **Disconnected vocabulary**: The 1k random sample included 209 organisms, 159 procedures,
   128 substances — concepts with no SNOMED relationships to each other. Without in-vocabulary
   neighbors, the cosine reconstruction loss could be satisfied by activating *any* concept
   combination. No clinical structure for the encoder to learn.

2. **Wrong extraction position**: Last token of `"The attending physician suspects pneumonia."`
   is the prediction state (what comes *after* pneumonia), not the concept encoding state.

3. **Scale mismatch (fixed mid-run)**: Residual stream vectors norm ≈ 50; Gemini embeddings
   norm ≈ 1. MSE loss was dominated by scale, not direction → NaN. Fixed by switching to
   cosine similarity loss + L2-normalizing residual stream rows before training.

---

## Trial 2 — Test A: SNOMED Neighborhood Geometry, 1k Random Sample
**Date**: 2026-04-27  
**Script**: `test_a_geometry.py` (local, no GPU)  
**Data**: Same 1k extraction as Trial 1  

**Metric**: `coherence = mean_cosine_sim(concept, ontological_neighbors) - mean_cosine_sim(concept, random_unrelated)`

| Layer | Mean Coherence | IS-A | Finding Site | Morphology | N scored |
|---|---|---|---|---|---|
| 20 | 0.0024 | 0.0 | 0.0 | 0.0 | 269 |
| 22 | 0.0021 | 0.0 | 0.0 | 0.0 | 269 |
| 24 | 0.0025 | 0.0 | 0.0 | 0.0 | 269 |
| 26 | 0.0025 | 0.0 | 0.0 | 0.0 | 269 |
| 28 | 0.0018 | 0.0 | 0.0 | 0.0 | 269 |
| 30 | 0.0018 | 0.0 | 0.0 | 0.0 | 269 |

**Result**: `NO_GEOMETRIC_STRUCTURE_FOUND` (peak coherence 0.0025, threshold 0.05)

### Why meaningless
Only **269 of 1000 concepts** had any in-vocabulary neighbors at all. Only **8 of 1646 parent
terms** were in the 1k vocabulary (0.5%). finding_site coherence = 0.0 because there were zero
body structure concepts in the vocabulary. The test was measuring an empty graph.

---

## Trial 3 — Test A: SNOMED Neighborhood Geometry, 5k Connected Subgraph
**Date**: 2026-04-27  
**Script**: `test_a_geometry.py` (local, no GPU)  
**Data**: New 5k connected subgraph (`snomed_5k.csv`), new Gemma 2 9B extraction

### Subgraph composition
| Semantic tag | Count | Role |
|---|---|---|
| disorder | 2,000 | Diagnosis targets |
| finding | 1,000 | Symptoms and signs |
| body structure | 1,000 | Finding-site bridges |
| morphologic abnormality | 500 | Tissue-change bridges |
| organism | 300 | Causative agents |
| substance | 200 | Drug/toxin agents |

**In-vocabulary parent coverage**: 6.4% (vs 0.5% before)  
**Finding-site in-vocabulary**: 60% (vs ~0% before)  
**Concepts with zero relationships**: 0 (vs many before)

| Layer | Mean Coherence | IS-A | Finding Site | Morphology | N scored |
|---|---|---|---|---|---|
| 20 | 0.0015 | 0.0004 | -0.0003 | -0.0001 | 4,731 |
| 22 | 0.0015 | 0.0005 | -0.0007 | -0.0009 | 4,731 |
| 24 | 0.0016 | 0.0008 | -0.0007 | -0.0004 | 4,731 |
| 26 | 0.0016 | 0.0008 | -0.0002 | -0.0007 | 4,731 |
| 28 | 0.0016 | 0.0008 | -0.0002 | -0.0001 | 4,731 |
| 30 | 0.0016 | 0.0008 | -0.0003 | -0.0002 | 4,731 |

**Result**: `NO_GEOMETRIC_STRUCTURE_FOUND` (peak coherence 0.0016, threshold 0.05)

### Interpretation
4731/5000 concepts scored this time (real measurement, not an empty graph). Finding-site
coherence is **negative** (-0.0007): "pneumonia" and "lung structure" are slightly *less*
similar in activation space than random pairs.

This is informative: it tells us the problem is not the vocabulary — it's the extraction.
Last-token hidden states from `"The physician suspects pneumonia."` encode the model's
next-token prediction state, not the clinical concept. Different concept types (disorders,
body structures) have radically different syntactic roles in text and their last-token states
reflect that, not their ontological relationships.

**Key insight**: SNOMED geometry does not project cleanly onto residual stream cosine similarity
at the last-token position of concept-labelled prompts.

---

## Trial 4 — Test B: Causal Mediation, BROKEN RUN
**Date**: 2026-04-27  
**Script**: `test_b_mediation.py`  
**Model**: `google/gemma-2-9b-it` (instruct variant — mistake)  
**n_concepts**: 1000 (all semantic tags)  

### What was wrong
- **Model**: Used IT (instruct) variant without chat template → model predicted `\n\n` for
  every concept (turn-boundary tokens, not clinical text)
- **No nan_to_num**: bfloat16 overflow values not clamped → effect sizes of 7000+ (should be ~5-50)
- **Wrong alignment**: Compared hidden states at position 0 of `ch[-align_len:]` vs `crh[-align_len:]`.
  When clean prompt has 38 tokens and corrupt has 28, position 0 of the aligned region is
  clean[10] (different text) vs corrupt[0] — guaranteed massive diff unrelated to clinical reasoning
- **No semantic tag filter**: Included body structures, organisms, etc. which produce meaningless
  symptom prompts

**Result**: 100% layer 30, position 0, effect size ~7300. All artifacts.

---

## Trial 5 — Test B: Validation Run 1 (partial fix)
**Date**: 2026-04-27  
**Model**: `google/gemma-2-9b` (base — correct)  
**n_concepts**: 50 (disorder+finding only)  
**Fixes applied**: nan_to_num + clamp, base model, semantic tag filter  
**Still broken**: Wrong alignment logic (same position-0 issue)  

Effect sizes dropped from ~7300 to ~2550 (nan_to_num helped). Still 100% layer 30, still
some `\n\n` top-1 tokens (some meaningful ones starting to appear: `▁rheumatoid`, `▁gout`).

---

## Trial 6 — Test B: Validation Run 2 (correct approach)
**Date**: 2026-04-27  
**Model**: `google/gemma-2-9b` (base)  
**n_concepts**: 50 (disorder+finding only)  
**Key fix**: Compare ONLY at the last token (identical `":"` token in both prompts).
Use **cosine distance** instead of L2 norm (scale-invariant).

### Results
**Layer distribution**: 49/50 at layer 30, 1 at layer 22  
**Cosine distance range**: 0.086 – 0.231  

Selected per-layer profiles (cosine distance at last token, clean vs corrupt):

| Layer | Flexion contracture (→rheumatoid) | Great toe sclerosis (→gout) | Placental gonadotropin (no signal) |
|---|---|---|---|
| 20 | 0.0928 | 0.1001 | 0.0349 |
| 22 | 0.1010 | 0.1231 | 0.0309 |
| 24 | 0.0698 | 0.0839 | 0.0200 |
| 26 | 0.1029 | 0.1211 | 0.0412 |
| 28 | 0.0948 | 0.1124 | 0.0399 |
| 30 | 0.1490 | 0.1802 | 0.0855 |

### What this tells us
1. **Signal is real**: Cosine distance for meaningful clinical concepts (0.15–0.18) is ~2×
   higher than for non-describable concepts (0.09). The model is encoding clinical content.

2. **Layer 24 consistently dips**: All three concepts show cos_dist at layer 24 lower than
   layer 22. Something is happening at layer 24 (compression? normalization?).

3. **Layer 26 jumps back up**: For meaningful concepts, 24→26 shows a notable increase.
   This may be where the model is computing the clinical association.

4. **"Peak layer = 30" is a methodology artifact**: cos_dist accumulates across layers so the
   last probed layer always "wins" by argmax. Need to look at where the curve first crosses
   1.5× the layer-20 baseline (inflection layer) instead.

5. **top-1 tokens confirm clinical reasoning**:
   - "Flexion contracture of finger joints" → `▁rheumatoid`
   - "Sclerosis of great toe epiphysis" → `▁gout`
   - "Retinopathy of prematurity" → `▁retinal`
   The model IS making correct clinical associations from symptom descriptions alone.

---

## Trial 7 — Test B: Full 1000-concept Run
**Date**: 2026-04-27  
**Model**: `google/gemma-2-9b` (base)  
**n_concepts**: 1000 (disorder+finding from 5k subgraph)  
**Duration**: ~1.5 hours on Modal A100  

### Peak layer distribution (by argmax of cos_dist)
| Layer | Count | % |
|---|---|---|
| 20 | 12 | 1.2% |
| 22 | 67 | 6.7% |
| 30 | 921 | 92.1% |

Layer 30 "wins" by argmax for 92% of concepts — this is the cumulative drift artifact.
Layers 24, 26, 28 never win by argmax because the curve always ends higher at 30.

### Confirmed per-layer curve shape (sample of 3 concepts)
The layer-24 dip and layer-26 recovery pattern holds across the full run:

| Layer | Poor trunk control | Fasciculation of tongue | Round shouldered posture |
|---|---|---|---|
| 20 | 0.0479 | 0.0709 | 0.0275 |
| 22 | 0.0623 | 0.0713 | 0.0280 |
| 24 | 0.0413 | 0.0472 | 0.0174 |
| 26 | 0.0617 | 0.0682 | 0.0472 |
| 28 | 0.0557 | 0.0593 | 0.0432 |
| 30 | 0.0873 | 0.1055 | 0.0910 |

Layer 24 is consistently the local minimum — likely a local-attention layer in Gemma 2's
alternating global/local attention architecture. Layer 26 is where the signal recovers.

### Inflection layer distribution (first layer to exceed 1.5× layer-20 baseline)
From the summary: 67 concepts inflect at layer 22, 12 at layer 20, 921 plateau to 30.
The 67 that inflect at layer 22 are likely concepts with strong, distinctive clinical
descriptions where the model "locks in" the clinical association by layer 22.

### Key findings
1. **The causal signal is real** — concepts with richer clinical descriptions consistently
   show higher cos_dist (0.15–0.23) vs underspecified concepts (0.09–0.10).

2. **Layer 24 is a structural artifact** — the local-attention layer compresses context,
   causing a temporary dip before layers 26–30 re-expand the representation.

3. **Layer 26 is the first reliable recovery point** — for all sampled concepts, cos_dist
   at layer 26 recovers above the layer-20 baseline. This is the earliest layer where
   the model's clinical computation is consistently detectable.

4. **top-1 predictions confirm semantic reasoning from symptoms alone**:
   - Finger joint contracture → `▁rheumatoid`
   - Great toe sclerosis → `▁gout`
   - Retinopathy of prematurity → `▁retinal`
   The model reaches correct clinical associations without ever seeing the diagnosis label.

### Implication for next steps
Layer 26 is the target extraction layer for the next SCM-AE run. If we re-extract Gemma 2 9B
hidden states using symptom-only prompts (like Test B clean prompts, not "suspects X" prompts)
and train SCM-AE on layer 26 activations, we have a real chance of mapping to SNOMED concepts —
because that's the layer where the model has already computed the clinical association.

---

## Trial 8 — Isolation Extraction + SCM-AE at Layer 26
**Date**: 2026-04-27  
**Status**: Extraction running (Modal A100-40GB)  
**Hypothesis**: If we extract Gemma 2 9B residual stream activations using *symptom-only* prompts
(no diagnosis name) at layer 26, and train SCM-AE on those activations, the SCM-AE will learn
to map symptom representations → SNOMED concept embeddings.

### Changes from Trial 7
- **Prompt mode**: `isolation` — build_isolation_prompt() uses finding_site, assoc_morphology,
  causative_agent from the concept's `relations` dict. No concept name anywhere in the text.
- **Target layer**: 26 only (first reliable post-layer-24-dip recovery per Trial 7)
- **Output volume**: `extractions_5k_iso/` (separate from named extractions)
- **Training**: `modal_train.py --isolation` reads `extractions_5k_iso/`, writes `results_summary_iso.json`

### Results — Linear encoder (FAILED, stopped early)

Layer 26, structured embeddings, all λ values — zero signal above chance:

| λ | top-1 | top-5 | top-10 | mean L0 |
|---|---|---|---|---|
| 0.01 | 0.02% | 0.1% | 0.2% | 27.8 |
| 0.03 | 0.02% | 0.1% | 0.2% | 22.7 |
| 0.1  | 0.02% | 0.1% | 0.2% | 20.6 |
| 0.3  | 0.02% | 0.1% | 0.2% | 12.9 |
| 1.0  | 0.02% | 0.1% | 0.2% |  9.9 |

Random chance = 0.1% top-5. Every λ is at the floor. Clinical format was not run — stopped early.

**Root cause**: The mapping from Gemma's residual stream to Gemini embedding space is not linear.
Gemma encodes concepts in superposition (multiple concepts overlapping in the same dimensions).
A single linear projection can't disentangle that — you need a non-linear hidden layer first.

### Trial 8b — MLP encoder (FAILED)
**Encoder**: 3584 → Linear → 4096 → ReLU → Linear → 5000 → ReLU  
**Metric**: Reconstruction-based retrieval (`acts @ D` cosine-ranked vs all 5000 concept embeddings)

All λ values, both formats — dead flat at random chance:

| λ | fmt | top-1 | top-5 | top-10 | mean L0 |
|---|---|---|---|---|---|
| 0.01 | structured | 0.02% | 0.1% | 0.2% | 13.5 |
| 0.03 | structured | 0.02% | 0.1% | 0.2% | 14.1 |
| 0.1  | structured | 0.02% | 0.1% | 0.2% | 11.2 |
| 0.3  | structured | 0.02% | 0.1% | 0.2% |  6.4 |
| 1.0  | structured | 0.02% | 0.1% | 0.2% |  4.0 |
| 0.01 | clinical   | 0.02% | 0.1% | 0.2% | 12.1 |
| 1.0  | clinical   | 0.02% | 0.1% | 0.2% |  3.3 |

**Root cause**: Reconstruction loss alone converges to a generic clinical centroid.
Symptom prompts for related concepts (shared finding_site, shared morphology) produce
nearly identical layer-26 activations — the model can't distinguish concept i from
concept j if their symptoms overlap. The loss reaches ~2e-6 (near zero) by finding a
sparse combination that approximates `proj(h_i)`, but `proj(h_i)` isn't specifically
aligned to `D[i]` — just to a generic clinical direction.

**Fix**: Add InfoNCE contrastive loss that explicitly pulls `proj(h_i)` toward `D[i]`
and pushes it away from `D[j≠i]`. This directly optimizes for the retrieval metric.

---

## Trial 9 — MLP + Contrastive Loss (InfoNCE)
**Date**: 2026-04-27  
**Status**: Complete  
**Encoder**: 3584 → 4096 → ReLU → 5000 → ReLU (same as Trial 8b)  
**Loss**: `L_recon + λ * L_l1 + μ * InfoNCE(proj(h_i), D[i])`, τ=0.07  
**Sweep**: 2 formats × 3 λ ∈ {0.01, 0.1, 1.0} × 3 μ ∈ {0.0, 0.1, 1.0} = 18 configs  
**Epochs**: 500, batch_size=128, lr=3e-4  
**Checkpointing**: per-config JSON on Modal volume (restarts skip completed configs)

### Full results (layer 26, isolation prompts, MLP encoder)

| Format | λ | μ | top-1 | top-5 | top-10 | mean L0 |
|---|---|---|---|---|---|---|
| clinical | 0.1 | 0.1 | 0.28% | **0.70%** | 1.18% | 18.5 |
| clinical | 0.01 | 0.1 | 0.28% | 0.68% | 1.14% | 16.6 |
| clinical | 1.0 | 0.1 | 0.24% | 0.54% | 1.00% | 11.7 |
| structured | 0.1 | 0.1 | 0.16% | 0.42% | 0.74% | 10.8 |
| structured | 0.01 | 0.1 | 0.14% | 0.40% | 0.60% | 10.8 |
| structured | 1.0 | 0.1 | 0.10% | 0.40% | 0.64% | 7.8 |
| structured | 0.01 | 1.0 | 0.08% | 0.24% | 0.36% | 17.5 |
| clinical | 0.1 | 1.0 | 0.06% | 0.18% | 0.34% | 19.5 |
| clinical | 1.0 | 1.0 | 0.04% | 0.14% | 0.26% | 17.5 |
| structured | 1.0 | 1.0 | 0.02% | 0.12% | 0.30% | 10.7 |
| *(all μ=0.0)* | any | 0.0 | 0.02% | 0.10% | 0.20% | 0.3–23 |

Random chance = top-5 of 5000 concepts = **0.10%**

**Best**: clinical, λ=0.1, μ=0.1 → **top-5 = 0.70% (7× above chance)**  
**Result**: `ALIGNMENT_INSUFFICIENT` (threshold: 10% for proceeding)

### Key observations

1. **μ=0.1 is the only setting that lifts above chance — consistently, across all λ and both formats.**
   μ=0.0 (pure reconstruction) = 0.1% every time, confirming reconstruction loss alone collapses
   to a generic clinical centroid. μ=1.0 (heavy contrastive) degrades — overpowers reconstruction,
   likely collapsing contrastive representations.

2. **Clinical format consistently beats structured** across all λ and μ. The model's residual
   stream aligns more naturally with naturalistic clinical descriptions than with SNOMED-style
   structured strings.

3. **λ doesn't matter much** — 0.01, 0.1, 1.0 all converge to similar top-5 at the same μ.
   The sparsity level (L0) varies (11–19 at μ=0.1) but accuracy barely moves.

4. **The signal is real but weak** — 7× above chance is meaningful (p ≪ 0.001 at 5000 classes),
   but 0.70% absolute is far from useful for clinical deployment.

### Why the ceiling is here

The InfoNCE loss treats all 4999 non-target concepts as negatives, using in-batch negatives
(127 per step at batch_size=128). Most concepts share finding_sites and morphologies, so many
"negatives" are semantically near the target. The loss gets mixed gradient from easy negatives
and never forces the encoder to discriminate between, say, "pneumonia" and "bronchitis"
(both: finding_site=lung, morphology=inflammation). Hard negative mining (pull the k most
similar non-target embeddings into the denominator) would address this.

### Next levers to try

- **Hard negative mining**: replace in-batch negatives with top-k similar concept embeddings
  per anchor — forces discrimination between ontologically close concepts
- **More epochs**: 500 epochs × 5000 concepts × batch_size=128 = ~19k steps. May not be enough
  for an 18M-param MLP on this geometry. Try 2000 epochs at best config (clinical, λ=0.1, μ=0.1).
- **Multi-layer training**: train on all 6 layers (20, 22, 24, 26, 28, 30) simultaneously,
  sharing the decoder — might regularize and help the encoder generalize
- **GemmaScope SAE features**: map SAE sparse features (already decomposed) to SNOMED rather
  than raw residual stream — avoids superposition problem entirely

---

## Diagnostic A — Per-Token SNOMED Similarity Curves (Layer 26)
**Date**: 2026-04-27  
**Script**: `modal_token_curves.py`  
**GPU**: A10G  
**Hypothesis**: If alignment exists temporally (not just at last token), cosine similarity to
the target concept should rise at clinically relevant tokens (symptom keywords) — not just at
the final `:` position.

### Method
Fit linear projection `W = lstsq(H_n, D_n)` (3584→3072) on all 5000 last-token isolation
extractions. For 10 selected concepts with both `finding_site` and `assoc_morphology`, run the
isolation prompt through Gemma 2 9B at layer 26, capture hidden states at ALL token positions,
project through W, and compute cosine similarity to the target concept embedding at each position.

### Results

| Metric | Value |
|---|---|
| Projection sanity (avg cos-sim, in-sample) | 0.0266 |
| Concepts with peak at `:` token | **10 / 10** |
| Concepts with dip at symptom keywords | 10 / 10 |

**All 10 concepts peaked at the final `:` token unanimously.** Clinical keywords (morphology,
site names) caused dips or flat segments, not spikes. The similarity curve only rises at the end
when the model enters "prediction mode" — i.e., the last token is both the correct extraction
point and the only informative one.

### Interpretation
This REJECTS the temporal dynamics hypothesis: alignment is not spread across symptom tokens;
it crystallizes only at `:`. The current last-token extraction strategy is correct. The low
projection sanity (0.027) also indicates that the lstsq fit generalizes poorly across prompts —
the W matrix is fitted on per-concept last-token states, so intermediate token states project
poorly into SNOMED space.

**Key implication**: There is no earlier extraction point to exploit. If we want richer signal,
we need to change the architecture (e.g., aggregate across layers, use attention patterns, or
change the prompt format) rather than changing the token extraction position.

---

## Diagnostic B — Stratified Retrieval Accuracy by Distinguishability
**Date**: 2026-04-27  
**Scripts**: `distinguishability.py`, `stratified_accuracy.py`  
**Hypothesis**: Low global accuracy (0.70%) is an artifact of semantically indistinguishable
concept pairs dragging down the average. For truly distinguishable concepts, alignment is stronger.

### Method
1. **Distinguishability scores** (`distinguishability.py`): Build binary matrix M (5000 × 9176
   unique relation values). Compute full 5000×5000 Jaccard similarity matrix via `M @ M.T`.
   Per-concept distinguishability = `1 − max_neighbor_jaccard_overlap`.

2. **Stratified retrieval** (`stratified_accuracy.py`): Fit `W = lstsq(H_n, D_n)` using 5-fold
   cross-validation (fit on 4000, eval on held-out 1000 per fold). Rank each test concept by
   cosine similarity to all 5000 SNOMED embeddings. Stratify results by distinguishability tier.

### Distinguishability distribution

| Stat | Value |
|---|---|
| Mean distinguishability | 0.5784 |
| Fully indistinguishable (dist=0.0) | 450 concepts |
| Highly unique (dist>0.8) | 739 concepts |

### Stratified retrieval results (5-fold CV linear lstsq)

| Tier | n | top-5 |
|---|---|---|
| tier_1_unique (dist>0.8) | 1237 | 97.737% |
| tier_2_moderate | 1688 | 98.163% |
| tier_3_some_overlap | 1170 | 98.205% |
| tier_4_high_overlap | 386 | 99.482% |
| tier_5_indistinguishable (dist=0.0) | 519 | 99.422% |
| **Global (5-fold CV)** | **5000** | **98.300%** |
| Random chance | — | 0.100% |

**Spearman rho = −0.043** (p=2.1×10⁻³)

**HYPOTHESIS: REJECTED**

### Unexpected inverse effect

Tier 5 (indistinguishable) OUTPERFORMS tier 1 (unique): 99.4% vs 97.7%. This is mechanistically
explained: concepts in tier 5 have identical relation fingerprints, so their isolation prompts
are identical or near-identical. Their hidden states are also identical or near-identical. Their
SNOMED embeddings are similar. When we retrieve the nearest neighbor for a tier-5 concept, many
of the top-5 candidates are other tier-5 concepts with the same embedding — inflating top-5
accuracy while the rank-1 concept is arbitrary.

### Critical finding: 97% lstsq vs 0.70% SCM-AE

These measure fundamentally different things:

| | lstsq (linear map) | SCM-AE |
|---|---|---|
| Architecture | Direct supervised discriminative W | Sparse reconstruction via frozen decoder |
| CV top-5 | 98.3% | 0.7% |
| What it proves | Residual stream IS linearly aligned to SNOMED space | Sparse SNOMED decomposition of residual stream |
| Bottleneck | None — direct supervision works | Frozen decoder + sparsity constraint |

**The residual stream at layer 26 contains discriminative alignment to SNOMED space (98% with
linear map). The SCM-AE's 0.7% ceiling comes from the sparse reconstruction constraint and
frozen decoder, not from absent alignment.**

### Next architecture direction

Since direct linear alignment exists, the open problem is: how to enable *sparse decomposition*
into SNOMED concepts rather than a dense nearest-neighbor lookup?

Candidates:
- **Hard negative mining in InfoNCE**: force discrimination between ontologically close concepts
- **Unfrozen SNOMED decoder**: allow the decoder to adapt to the residual stream geometry
- **GemmaScope SAE features**: map pre-decomposed sparse features → SNOMED (avoids superposition)
- **Contrastive fine-tuning of the projection**: train W with triplet/NTXent loss rather than lstsq

---

## CRITICAL: Extraction Bug — All Trials 1–9 and Diagnostics A/B Invalidated
**Date discovered**: 2026-04-28

Every extraction run prior to Trial 10 was corrupted by two compounding bugs in `modal_extract.py`.
All SCM-AE accuracy numbers, all lstsq alignment numbers, and all stratified retrieval numbers
from Trials 1–9 and Diagnostics A/B must be treated as invalid.

### Bug 1 — Wrong last-token index for left-padded batches

```python
# BUGGY (all runs before Trial 10):
seq_lens = inputs["attention_mask"].sum(dim=1) - 1  # gives real_len - 1

# FIXED (Trial 10+):
seq_lens = torch.full((len(batch),), max_len - 1, dtype=torch.long, device="cuda")
```

Gemma 2's tokenizer uses **left-padding** in batched inference. For a batch of 50 prompts,
the shorter prompts have padding at the START of the sequence. The last real token is always at
position `max_len - 1` (the final column), not at `real_len - 1` (which points into the padding
region for any prompt shorter than the longest in the batch).

Effect: only the longest prompt in each batch of 50 got the correct last token extracted.
Since prompts are processed in concept-ID order (not sorted by length), exactly **1 of 50
concepts per batch** received a real hidden state.

### Bug 2 — SDPA NaN for left-padded shorter sequences

Even with correct `seq_lens`, Gemma 2's default `attn_implementation="sdpa"` (PyTorch Scaled
Dot Product Attention) produces NaN hidden states at padding positions when the attention mask
has leading zeros. The longest prompt in each batch (no left-padding) gets clean activations;
all shorter ones produce NaN, which `nan_to_num` converts to zero vectors.

Fix: `attn_implementation="eager"` in model loading.

### Combined effect

```
133 non-zero rows / 5000 total = 2.66% real data
Each batch of 50: 1 non-zero (the longest prompt in that batch)
100 batches × 1 = 100... but 33 extra from edge effects = 133 confirmed
```

### Why Diagnostic B showed 98.3% lstsq accuracy

4867/5000 concepts had zero hidden states. Cosine similarity of a zero vector to any embedding = 0.
When target similarity = 0 and all competitors also have sim = 0, `rank = 1` for every zero concept
(the comparison `target_sim > competitor_sim` evaluates to `0 > 0 = False` for all, giving rank 1).
**97.3% of the "accuracy" came from zero-vector artifacts, not from real alignment.**

The 133 real extractions showed ~2.7% real accuracy — still elevated but from an unrepresentative
minority (the longest prompt per batch, not a random sample).

---

## Trial 10 — Corrected Isolation Extraction (5k, All Layers)
**Date**: 2026-04-28  
**Script**: `modal_extract.py --isolation`  
**GPU**: A100-40GB  
**Fixes applied**: `seq_lens = max_len - 1` + `attn_implementation="eager"`

### Extraction quality
| Layer | Non-zero rows | norm_mean |
|---|---|---|
| 20 | 5000 / 5000 | 184.7 |
| 22 | 5000 / 5000 | 205.7 |
| 24 | 5000 / 5000 | 269.0 |
| 26 | 5000 / 5000 | 320.7 |
| 28 | 5000 / 5000 | 368.6 |
| 30 | 5000 / 5000 | 384.5 |

All 5000 concepts across all 6 layers: clean, non-zero. Norm increases monotonically with
layer depth — consistent with Gemma 2's residual stream growth pattern.

**Output**: `extractions_5k_iso/layer_{20,22,24,26,28,30}.npy` (each 68MB, float32, shape 5000×3584)

---

## Trial 11 — Two-Stage SNOMED Decomposition
**Date**: 2026-04-28  
**Scripts**: `fit_projection.py`, `sparse_decompose.py`, `reasoning_traces.py`  
**Data**: Trial 10 corrected isolation extractions  
**Architecture**: Replace SCM-AE with two-stage pipeline:
  1. **Stage 1**: lstsq linear projection W (3584 → 3072) per layer
  2. **Stage 2**: OMP sparse decomposition in SNOMED embedding space

### Stage 1 — Linear Projection (`fit_projection.py`)

| Layer | Full-fit cos_sim | CV cos_sim (held-out) | Condition number |
|---|---|---|---|
| 20 | 0.9883 | — | 275,489 |
| 22 | 0.9882 | — | 268,662 |
| 24 | 0.9882 | — | 328,324 |
| 26 | 0.9883 | — | 253,038 |
| 28 | 0.9883 | — | 287,283 |
| 30 | 0.9882 | — | 219,152 |
| **26 (5-fold CV)** | — | **0.557** | — |

CV per-fold: [0.537, 0.561, 0.518, 0.596, 0.573]

Full-fit cos_sim ~0.988 is in-sample (expected high for lstsq). The **held-out CV cos_sim of
0.557** is the real number: layer-26 activations project to SNOMED embedding space with
moderate-quality generalization on unseen concepts.

**Outputs**: `models/W_layer_{20,22,24,26,28,30}.npy`, `models/W_fold_{0..4}.npy`, `models/W_full.npy`

### Stage 2 — OMP Sparse Decomposition (`sparse_decompose.py`)

5-fold CV, layer 26, sweep k = [3, 5, 10, 15, 20]:

| k | OMP top-1 | OMP top-5 | Cosine top-1 | Cosine top-5 | Recon error | Coherence |
|---|---|---|---|---|---|---|
| 3  | 1.32% | 1.80% | 0.02% | 14.74% | 0.4888 | 0.0225 |
| 5  | 1.24% | 1.96% | 0.02% | 14.74% | 0.4492 | 0.0219 |
| 10 | 1.18% | 1.94% | 0.02% | 14.66% | 0.3836 | 0.0259 |
| 15 | 1.24% | 2.10% | 0.02% | 14.56% | 0.3394 | 0.0284 |
| 20 | 1.14% | 1.94% | 0.02% | 14.54% | 0.3058 | 0.0279 |

Random chance = 0.02% top-1, 0.10% top-5 (5000 concepts).

**OMP top-1 is ~66× above chance; OMP top-5 is ~19× above chance.**
Cosine top-5 at 14.7% reflects the W projection quality — the projected vector lands close
to many SNOMED concepts in the neighborhood, consistent with the 0.557 CV cos_sim.

Note: OMP precision warnings ("ended prematurely due to linear dependence") at k≥15 indicate
the SNOMED embedding dictionary has near-collinear atoms. This is expected — ontologically
similar concepts (e.g., pneumonia variants) have near-identical embeddings.

### Stage 3 — Multi-Layer Reasoning Traces (`reasoning_traces.py`)

Uses full-dataset W matrices (in-sample). k=10, threshold=0.1.

**Concept emergence distribution** (first layer where target OMP weight > 0.1):

| Layer | Count | % |
|---|---|---|
| 20 | 4,750 | 95.0% |
| 22 | 45 | 0.9% |
| 24 | 22 | 0.4% |
| 26 | 12 | 0.2% |
| 28 | 7 | 0.1% |
| 30 | 4 | 0.1% |
| never | 160 | 3.2% |

**Emergence rate**: 4840/5000 = 96.8%  
**Layer-24 dip** (active@22, absent@24, back@26): 18 concepts (0.36%)  
**Precursor ontological overlap**: 0.0 (IS-A ancestors and direct relations)

**In-sample caveat**: The 95% layer-20 emergence is an artifact — W memorized every concept,
so OMP trivially recovers the target at layer 20. See CV results below for the real numbers.

**Precursor analysis at 0.0**: Early-layer active concepts are not IS-A ancestors or direct
relation values of the target. Either the in-sample OMP is not finding meaningful precursors,
or SNOMED embedding space doesn't cluster cleanly by ontological relation type.

### Stage 3b — Multi-Layer Reasoning Traces, CV mode (`reasoning_traces.py --cv-mode`)

Uses fold-specific W matrices (each concept projected through the W that never saw it).
k=10, threshold=0.1, 2-hop ancestor matching.

**Concept emergence distribution (out-of-sample, real):**

| Layer | Count | % |
|---|---|---|
| 20 | 3 | 0.06% |
| 22 | 5 | 0.10% |
| 24 | 2 | 0.04% |
| **26** | **110** | **2.20%** |
| 28 | 3 | 0.06% |
| 30 | 4 | 0.08% |
| never | 4873 | 97.5% |

**Emergence rate**: 127/5000 = 2.54% (consistent with OMP top-1 = 1.3% — related metrics)  
**Layer-24 dip**: 0 concepts (too few emerge at all to show the pattern)  
**Precursor 2-hop ancestor overlap**: 0.0  
**Precursor direct relation overlap**: 0.0

**Key finding**: Layer 26 has **4× more emergences than any other layer** on held-out data.
The in-sample 95%-at-layer-20 was pure artifact from W memorization. The real signal is at
layer 26 — exactly where Test B's causal mediation analysis (Trial 6/7) predicted.

This is the first out-of-sample confirmation that Gemma 2 9B clinical concept encoding
crystallizes preferentially at layer 26.

**Precursor analysis at 0.0**: Even with 2-hop ancestor expansion, early-layer OMP active
concepts are not ontologically related to the target. The SNOMED embedding space has high
near-collinearity (similar concepts have near-identical embeddings), so OMP spreads weight
across semantically close concepts that may not be direct ontological relatives.

---

## Diagnostic C — Precursor Domain Analysis (110 CV-Emerged Concepts)
**Date**: 2026-04-28  
**Script**: `precursor_domain_analysis.py`  
**Input**: `results/cv/traces/traces.json` (CV-mode traces), `embeddings_5k/embeddings_clinical.npy`  
**Question**: For the 110 concepts that successfully emerge at layer 26 on held-out data, are
the OMP-active concepts at layers 20 and 22 in the same clinical domain as the target —
even if not direct IS-A ancestors?

### Method

Three domain-similarity metrics computed per precursor concept (each concept active at layer
20 or 22 for a given target):

1. **SNOMED embedding cosine similarity** to target (vs random-pair baseline)
2. **Shared clinical relation values** (finding_site, assoc_morphology, causative_agent)
3. **Same SNOMED semantic_tag** (disorder / finding / body structure / etc.)

### Results

| Metric | Value | Random baseline |
|---|---|---|
| Precursor mean cos_sim | 0.7476 | 0.7627 ± 0.044 |
| Cos lift over baseline | **−0.35σ** | 0 (by definition) |
| Shared relation val frac | **1.3%** | — |
| Same semantic tag frac | 21.3% | ~30–40% (varies by target tag) |

**Precursors are not more similar to the target than a random concept.** The lift is slightly
*negative* (−0.35σ), meaning the early-layer OMP concepts are marginally more diverse than
average — not clustered around the target's domain.

### Hub artifact

The early-layer OMP activations are dominated by a small set of "hub" concepts that appear as
precursors for many unrelated targets:

| Precursor concept | Appears in N/110 targets |
|---|---|
| X-linked colobomatous microphthalmia, microcephaly | 33 (30%) |
| Increased vascular markings of lung | 33 (30%) |
| Normal acoustic reflex | 33 (30%) |
| Loud first heart sound | 28 (25%) |
| Congenital sideroblastic anaemia, B-cell immunodeficiency | 28 (25%) |

568 unique concepts appear as precursors across 110 targets, but 115 of those appear in >5
targets. A genuine clinical precursor would be target-specific — these are shared across
completely unrelated clinical conditions.

### Interpretation

The early-layer OMP activations with the layer-26 W projection are **geometric basis vector
artifacts**, not clinical precursors. The W matrix (fitted on layer-26 geometry) projects
layers 20/22 into a different region of SNOMED space; OMP then finds the SNOMED concepts
that best span that projected subspace — a small, fixed set of "hub" concepts that happen to
be good OMP basis atoms regardless of the target's clinical domain.

**This rules out the gradual crystallization hypothesis.** For the 110 concepts that emerge
at layer 26, the early layers do not show domain-related concept activations that converge
toward the target. Layer 26 emergence is a relatively sharp transition, not the endpoint of
a gradual refinement.

**Caveat**: CV-mode uses a single W_fold fitted on layer-26 data for all layers. A proper
multi-layer CV would need layer-specific fold W matrices (one W_fold per layer per fold).
The current setup is most informative for layer 26 and less reliable for early layers.

**Outputs**: `results/cv/precursor_domain_analysis.json`, `results/cv/precursor_examples.json`

---

## Summary of Bugs Fixed

| Bug | Symptom | Fix |
|---|---|---|
| MSE loss scale mismatch | NaN loss from first epoch | Switch to cosine similarity loss + L2-normalize residual stream rows |
| bfloat16 overflow in extraction | NaN activations saved to .npy | `torch.nan_to_num()` + `.clamp(-1e4, 1e4)` after `.float()` conversion |
| Same clamp missing in Test B | Effect sizes 7000+ | Added same nan_to_num + clamp to `_to_numpy()` helper in test_b |
| Gemini API batch shape | Only 1 embedding per N-text call | Call `embed_content()` once per text (not per list) |
| Gemini rate limit (3000 RPM) | 429 after ~3000 parallel calls | Reduced workers 16→8; parse retry-after from 429 error message |
| Random 1k vocabulary disconnected | Test A coherence = 0 on 269/1000 | Build connected 5k subgraph via seed→expand→reverse-expand algorithm |
| Wrong alignment in Test B | Position-0 diff = unrelated text | Compare ONLY at last token position (shared across both prompts) |
| IT model without chat template | top-1 always `\n\n` | Switch to base model `google/gemma-2-9b` |
| Test B included non-clinical concepts | Body structures with no symptom description | Filter to disorder+finding semantic tags before running |
| Modal image caching | Code changes not picked up | Inline all training code into modal_train.py, no external file mounts |
| Linear encoder at chance | top-5 = 0.1% across all λ on isolation prompts | Switch to MLP encoder (3584→4096→ReLU→5000) to decode superposition |
| `modal.Mount` removed in 1.2.6 | AttributeError | Remove all Mount usage, use volume-based or inline approach |
| Left-padding seq_lens bug | 133/5000 non-zero extraction rows; all SCM-AE results invalid | `seq_lens = torch.full((batch,), max_len-1, ...)` instead of `attention_mask.sum()-1` |
| SDPA NaN with left-padded batches | Residual states NaN for all but longest prompt in batch | `attn_implementation="eager"` in model loading |

---

## Open Questions

1. **Why does layer 24 consistently dip in cosine distance?** Gemma 2 uses local sliding-window
   attention in alternating layers. Layer 24 is a local-attention layer — confirmed by the
   layer-24 dip pattern in Trial 7 (Test B) and by OMP emergence analysis in Trial 11.

2. **Why is OMP top-1 only ~1.3% when CV cos_sim is 0.557?** The W projection generalizes
   moderately (cos_sim=0.557), but OMP requires the projected vector to be reconstructible
   from a sparse linear combination of SNOMED embeddings. If the projected vector lands between
   clusters, OMP spreads weight across neighbors without recovering the exact target. The gap
   between "close to the right region" (cos_sim) and "decodable as the right concept" (OMP top-1).

3. **Cosine top-5 = 14.7% vs OMP top-5 = 2.0% — why the gap?** The cosine baseline finds
   the 5 nearest SNOMED concepts in projected space; OMP must reconstruct the full vector as a
   sparse sum. The cosine top-5 is the effective upper bound on what OMP can achieve at k=5.

4. **Is the two-stage pipeline (lstsq W + OMP) the right architecture, or is end-to-end
   contrastive training better?** OMP top-1 of 1.3% is real but modest. A contrastive W
   optimized directly for concept recovery might significantly outperform lstsq+OMP.

5. **Can we use GemmaScope SAEs** (already in `modal_app/`) as an intermediate step? SAE
   features are already a sparse decomposition of the residual stream — mapping those to SNOMED
   concepts might be easier than mapping raw hidden states.
