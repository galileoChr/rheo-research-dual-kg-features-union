"""
MODEL CONFIGURATION
Change the model here. Everything else adapts automatically.
Requirements for any model swap:
  1. Model must be on HuggingFace with weights accessible via your HF token
  2. GemmaScope / SAE transcoders must exist for the model
  3. circuit-tracer must support the model (directly or via nnsight backend)

Current supported combinations (as of April 2026):
  - Gemma 3 4B  + GemmaScope 2 transcoders (nnsight backend) <- DEFAULT, recommended
  - Gemma 3 1B  + GemmaScope 2 transcoders (nnsight backend) - smaller, faster, less clinical knowledge
  - Gemma 3 12B + GemmaScope 2 transcoders (nnsight backend) - better knowledge, needs A10G/A100
  - Gemma 3 27B + GemmaScope 2 transcoders (nnsight backend) - best knowledge, needs A100 80GB
  - Gemma 2 2B  + GemmaScope 1 transcoders (TransformerLens backend) - most battle-tested, oldest
  - Llama 3.2 1B + circuit-tracer built-in transcoders - non-Gemma option
  
NOT YET SUPPORTED (no transcoders trained as of April 2026):
  - Gemma 4 (E2B, E4B, 26B, 31B) - model is too new, no SAEs/transcoders available yet
"""

# --- CHANGE THESE TO SWAP MODELS -------------------------------
MODEL_ID = "google/gemma-2-2b-it"        # HuggingFace model ID  (-it = instruction-tuned)
TRANSCODER_SET = "gemma"                  # GemmaScope 1 transcoder repo (compatible with -it)
BACKEND = "transformerlens"               # "nnsight" for Gemma 3, "transformerlens" for Gemma 2
GPU_TYPE = "A10G"                           # "T4" for <=4B, "A10G" for 12B, "A100" for 27B+
MAX_NEW_TOKENS = 200                         # enough for a real clinical response
DTYPE = "float32"                           # "float32" avoids TL dtype mismatch; use "float16" for more speed
# Attribution tuning to reduce GPU memory
ATTR_BATCH_SIZE = 16
MAX_FEATURE_NODES = 80
ATTR_OFFLOAD = "disk"  # "cpu", "disk", or None

# Anchor debugging (force these terms to be traced if set)
FORCE_ANCHORS = ["sepsis", "lactate", "norepinephrine", "blood"]

# Optional feature-label sources
FEATURE_LABEL_REPO = ""  # e.g. "google/gemma-scope-2-4b-it" if labels are provided
FEATURE_LABEL_FILES = (
    "feature_labels.json",
    "feature_metadata.json",
    "feature_descriptions.json",
    "labels.json",
)
NEURONPEDIA_MODEL_ID = "gemma-2-2b"  # Neuronpedia uses the base model ID for both base and -it
NEURONPEDIA_SOURCE_ID = "25-gemmascope-transcoder-16k"  # fallback if layer not in map below
# GemmaScope transcoder layers for Gemma-2-2B (26 layers total, transcoders exist for most).
# Pattern: {layer}-gemmascope-transcoder-16k
NEURONPEDIA_SOURCE_BY_LAYER = {
    layer: f"{layer}-gemmascope-transcoder-16k"
    for layer in range(26)
}

# Bump this string when you redeploy to verify the running version via /health.
DEPLOY_TAG = "2026-04-21-gemma-it"
# ---------------------------------------------------------------

# Derived settings (don't edit these directly)
MODEL_SHORT_NAME = MODEL_ID.split("/")[-1]
IS_GEMMA3 = "gemma-3" in MODEL_ID.lower()
IS_GEMMA2 = "gemma-2" in MODEL_ID.lower()
NEEDS_NNSIGHT = BACKEND == "nnsight"
