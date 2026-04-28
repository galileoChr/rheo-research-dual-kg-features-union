"""
Task 3: Extract residual stream activations from Gemma 2 9B on Modal GPU.

Runs clinical prompts for all 1,000 SNOMED concepts through Gemma 2 9B and
extracts hidden states at layers 20, 22, 24, 26, 28, 30 (last token position).

Saves per-layer numpy arrays to a Modal Volume.

Usage:
  modal run modal_extract.py               # full run
  modal run modal_extract.py --dry-run     # validate config, no GPU
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

APP_NAME = "oc-lrt-extract"
VOLUME_NAME = "oc-lrt-vol"
MODEL_ID = "google/gemma-2-9b"
TARGET_LAYERS = [20, 22, 24, 26, 28, 30]
BATCH_SIZE = 50

# Named (original) prompt — concept identity is explicit
PROMPT_TEMPLATE_NAMED = (
    "A 55-year-old patient presents to the emergency department. "
    "The attending physician suspects {preferred_term}."
)

VOL_OUT_NAMED = "/vol/extractions_5k"
VOL_OUT_ISO   = "/vol/extractions_5k_iso"

# ---------------------------------------------------------------------------
# Modal setup
# ---------------------------------------------------------------------------

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.3.1",
        "transformers==4.42.4",
        "accelerate==0.31.0",
        "numpy==1.26.4",
        "pyyaml",
    )
)

# ---------------------------------------------------------------------------
# Isolation prompt builder (mirrors test_b logic — no concept name in text)
# ---------------------------------------------------------------------------

def _first_val(v) -> str | None:
    """Return the first value from a pipe-separated string or list; None if empty."""
    if isinstance(v, list):
        return v[0].strip() if v else None
    if isinstance(v, str):
        return v.split("|")[0].strip() or None
    return None


def build_isolation_prompt(concept: dict) -> str:
    """Clinical isolation prompt built from SNOMED relations only."""
    relations = concept.get("relations", {})
    parts: list[str] = []

    site = _first_val(relations.get("finding_site"))
    morph = _first_val(relations.get("assoc_morphology"))
    agent = _first_val(relations.get("causative_agent"))

    if site:
        parts.append(f"affecting the {site.lower()}")
    if morph:
        parts.append(f"with {morph.lower()} changes")
    if agent:
        parts.append(f"likely caused by {agent.lower()}")

    if not parts:
        parent = _first_val(relations.get("parents") or concept.get("semantic_tag", "condition"))
        parts.append(f"consistent with a {(parent or 'condition').lower()}")

    symptom_desc = ", ".join(parts)
    return (
        f"A 58-year-old patient presents to the emergency department with symptoms "
        f"{symptom_desc}. Based on the clinical presentation, the attending physician's "
        f"assessment is:"
    )


# ---------------------------------------------------------------------------
# Structured logger (inline — Modal workers don't have local utils/ on PATH)
# ---------------------------------------------------------------------------

def _log(level: str, step: str, msg: str, **kwargs) -> None:
    import json as _json, sys as _sys
    record = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "level": level, "module": "extract", "step": step, "msg": msg,
    }
    record.update(kwargs)
    print(_json.dumps(record), file=_sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Extraction function
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def extract_activations(concepts_json: str, isolation: bool = False, dry_run: bool = False) -> str:
    import os
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    concepts: list[dict] = json.loads(concepts_json)
    mode = "isolation" if isolation else "named"
    out_dir = Path(VOL_OUT_ISO if isolation else VOL_OUT_NAMED)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        sample_prompts = [
            build_isolation_prompt(c) if isolation
            else PROMPT_TEMPLATE_NAMED.format(preferred_term=c["preferred_term"])
            for c in concepts[:3]
        ]
        for p in sample_prompts:
            _log("INFO", "dry_run_prompt", p[:180])
        _log("INFO", "dry_run", f"Dry run — mode={mode}, output={out_dir}")
        return json.dumps({"status": "dry_run", "mode": mode, "n_concepts": len(concepts)})

    # Load model
    _log("INFO", "load_model", f"Loading {MODEL_ID}")
    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        token=hf_token,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        output_hidden_states=True,
        attn_implementation="eager",   # avoids SDPA NaN with left-padded batches
    )
    model.eval()
    gpu_mem = torch.cuda.memory_allocated() / 1e9
    _log("INFO", "load_model", f"{MODEL_ID} loaded", elapsed_s=round(time.time() - t0, 1), gpu_mem_gb=round(gpu_mem, 1))

    # Validate layer indices
    num_layers = model.config.num_hidden_layers
    invalid = [l for l in TARGET_LAYERS if l >= num_layers]
    if invalid:
        _log("ERROR", "validate_layers", f"Invalid layer indices: {invalid}", suggestion=f"Use layers < {num_layers}")
        raise ValueError(f"Invalid layers: {invalid}")
    _log("INFO", "validate_layers", f"Model has {num_layers} layers. Extracting: {TARGET_LAYERS}")

    # Storage: {layer: list of (hidden_dim,) vectors}
    layer_store: dict[int, list] = {l: [] for l in TARGET_LAYERS}
    token_counts: list[int] = []

    total_batches = (len(concepts) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(total_batches):
        batch = concepts[batch_idx * BATCH_SIZE: (batch_idx + 1) * BATCH_SIZE]
        if isolation:
            prompts = [build_isolation_prompt(c) for c in batch]
        else:
            prompts = [PROMPT_TEMPLATE_NAMED.format(preferred_term=c["preferred_term"]) for c in batch]

        try:
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to("cuda")

            with torch.no_grad():
                outputs = model(**inputs)

            # hidden_states[0] = embedding layer, hidden_states[i+1] = after transformer layer i
            hidden_states = outputs.hidden_states

            # Last non-padding token index per sample.
            # Gemma 2 uses LEFT-padding, so real tokens are at the END of the
            # sequence. For left-padded batches the last real token is always at
            # position (max_len - 1), regardless of per-sample length.
            # Using attention_mask.sum()-1 would give the count of real tokens
            # minus 1, which points into the padding region for shorter samples.
            max_len = inputs["input_ids"].shape[1]
            seq_lens = torch.full(
                (len(batch),), max_len - 1, dtype=torch.long, device="cuda"
            )
            token_counts.extend(inputs["attention_mask"].sum(dim=1).cpu().tolist())

            for layer in TARGET_LAYERS:
                hs = hidden_states[layer + 1]  # (batch, seq, hidden_dim)
                # gather last token
                idx = seq_lens.view(-1, 1, 1).expand(-1, 1, hs.size(-1))
                last_tok = hs.gather(1, idx).squeeze(1)  # (batch, hidden_dim)
                # Convert bf16→f32, clamp large values, replace any NaN/Inf
                last_tok = last_tok.float()
                last_tok = torch.nan_to_num(last_tok, nan=0.0, posinf=1e4, neginf=-1e4)
                last_tok = last_tok.clamp(-1e4, 1e4)
                layer_store[layer].extend(last_tok.cpu().numpy())

            gpu_mem = torch.cuda.memory_allocated() / 1e9
            _log("PROGRESS", "extract_batch",
                 f"Batch {batch_idx + 1}/{total_batches} done",
                 batch=batch_idx + 1,
                 total_batches=total_batches,
                 elapsed_s=round(time.time() - t0, 1),
                 gpu_mem_gb=round(gpu_mem, 1))

        except torch.cuda.OutOfMemoryError:
            gpu_mem = torch.cuda.memory_allocated() / 1e9
            _log("ERROR", "extract_batch",
                 "CUDA OOM",
                 batch=batch_idx + 1,
                 gpu_mem_gb=round(gpu_mem, 1),
                 suggestion=f"Reduce batch size from {BATCH_SIZE} to {BATCH_SIZE // 2}")
            raise

    # Save arrays
    for layer in TARGET_LAYERS:
        arr = np.array(layer_store[layer], dtype=np.float32)  # (1000, hidden_dim)
        out_path = out_dir / f"layer_{layer}.npy"
        np.save(str(out_path), arr)
        size_mb = out_path.stat().st_size / 1e6
        nan_count = int(np.isnan(arr).sum())
        norm_mean = round(float(np.linalg.norm(arr, axis=1).mean()), 4)
        _log("INFO", "save_layer", f"Saved {out_path}", layer=layer, shape=list(arr.shape),
             size_mb=round(size_mb, 2), nan_count=nan_count, norm_mean=norm_mean)

    # Metadata
    meta = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "mode": mode,
        "prompt_template": "isolation" if isolation else PROMPT_TEMPLATE_NAMED,
        "layers": TARGET_LAYERS,
        "n_concepts": len(concepts),
        "hidden_dim": int(layer_store[TARGET_LAYERS[0]][0].shape[-1]) if layer_store[TARGET_LAYERS[0]] else None,
        "avg_token_count": round(sum(token_counts) / len(token_counts), 1) if token_counts else None,
    }
    meta_path = out_dir / "extraction_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    _log("INFO", "save_meta", f"Saved extraction_meta.json", path=str(meta_path))

    vol.commit()
    _log("INFO", "done", "Extraction complete", total_elapsed_s=round(time.time() - t0, 1))
    return json.dumps({"status": "ok", "layers": TARGET_LAYERS, "n_concepts": len(concepts)})


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    strings_json: str = "snomed_5k_strings.json",
    isolation: bool = False,
    dry_run: bool = False,
) -> None:
    concepts_path = Path(strings_json)
    if not concepts_path.exists():
        print(f"[ERROR] {concepts_path} not found. Run snomed_strings.py first.", file=sys.stderr)
        sys.exit(1)

    mode = "isolation" if isolation else "named"
    vol_out = VOL_OUT_ISO if isolation else VOL_OUT_NAMED
    concepts = json.loads(concepts_path.read_text(encoding="utf-8"))
    print(f"[INFO] Mode={mode} | {len(concepts)} concepts → {vol_out}", flush=True)

    result = extract_activations.remote(json.dumps(concepts), isolation=isolation, dry_run=dry_run)
    print(f"[INFO] Done: {result}")
