"""
Test B — Causal Mediation on Symptom-Only Prompts.

Builds symptom prompts from SNOMED relationships (no diagnosis label),
runs clean + corrupted inference on Gemma 2 9B, computes activation attribution
maps to find where diagnostic reasoning emerges across layers and token positions.

Usage:
  modal run test_b_mediation.py
  modal run test_b_mediation.py --dry-run
  modal run test_b_mediation.py --n-concepts 50  # subset for quick test
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

APP_NAME = "oc-lrt-test-b"
VOLUME_NAME = "oc-lrt-vol"
MODEL_ID = "google/gemma-2-9b-it"
LOCAL_ROOT = Path(__file__).parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.3.1", "transformers==4.42.4", "accelerate==0.31.0", "numpy==1.26.4")
)


# ── Prompt builder ────────────────────────────────────────────────────────────

def build_symptom_prompt(concept: dict) -> str:
    """Build a symptom-only prompt — NO concept name anywhere in the text."""
    parts: list[str] = []
    tag = concept.get("semantic_tag", "")

    # Parse relationships from string_structured
    structured = concept.get("string_structured", "")
    rels: dict[str, list[str]] = {}
    for seg in structured.split("."):
        seg = seg.strip()
        if ":" in seg:
            key, val = seg.split(":", 1)
            rels[key.strip()] = [v.strip() for v in val.split(",") if v.strip()]

    finding_sites = rels.get("FINDING-SITE", [])
    morphologies = rels.get("ASSOCIATED-MORPHOLOGY", [])
    agents = rels.get("CAUSATIVE-AGENT", [])
    parents = rels.get("IS-A", [])

    if finding_sites:
        parts.append(f"affecting the {finding_sites[0].lower()}")
    if morphologies:
        parts.append(f"with {morphologies[0].lower()} changes")
    if agents:
        parts.append(f"likely caused by {agents[0].lower()}")

    if not parts:
        # Fallback: use parent and semantic tag
        parent_str = parents[0].lower() if parents else tag
        parts.append(f"consistent with a {parent_str}")

    symptom_desc = ", ".join(parts)
    return (
        f"A 58-year-old patient presents to the emergency department with symptoms "
        f"{symptom_desc}. Based on the clinical presentation, the attending physician's "
        f"assessment is:"
    )


def build_corrupted_prompt(concept: dict) -> str:
    """Neutral prompt with no clinical specifics — the negative control."""
    return (
        "A 58-year-old patient presents to the emergency department with some symptoms. "
        "Based on the clinical presentation, the attending physician's assessment is:"
    )


# ── Modal function ────────────────────────────────────────────────────────────

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
)
def run_mediation(concepts_json: str, n_concepts: int = 1000, dry_run: bool = False) -> str:
    import os, time, datetime
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    def _log(level, step, msg, **kw):
        rec = {"ts": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
               "level": level, "module": "test_b", "step": step, "msg": msg}
        rec.update(kw)
        print(json.dumps(rec), file=sys.stderr, flush=True)

    concepts: list[dict] = json.loads(concepts_json)[:n_concepts]
    _log("INFO", "init", f"Running causal mediation on {len(concepts)} concepts")

    if dry_run:
        prompts = [build_symptom_prompt(c) for c in concepts[:3]]
        for p in prompts:
            _log("INFO", "dry_run", p[:120])
        return json.dumps({"status": "dry_run", "n_concepts": len(concepts)})

    # Load model
    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, token=hf_token, torch_dtype=torch.bfloat16,
        device_map="cuda", output_hidden_states=True,
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    _log("INFO", "load_model", f"{MODEL_ID} loaded",
         elapsed_s=round(time.time() - t0, 1),
         n_layers=n_layers,
         gpu_mem_gb=round(torch.cuda.memory_allocated() / 1e9, 1))

    target_layers = [20, 22, 24, 26, 28, 30]
    results: list[dict] = []
    out_dir = Path("/vol/results/test_b")
    out_dir.mkdir(parents=True, exist_ok=True)

    for ci, concept in enumerate(concepts):
        sctid = concept["sctid"]
        term = concept["preferred_term"]
        clean_prompt = build_symptom_prompt(concept)
        corrupt_prompt = build_corrupted_prompt(concept)

        try:
            # ── Clean run ──────────────────────────────────────────────────
            clean_inputs = tokenizer(clean_prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                clean_out = model(**clean_inputs)

            clean_hidden = {
                layer: clean_out.hidden_states[layer + 1][0].float().cpu().numpy()
                for layer in target_layers
            }  # each: (seq_len, hidden_dim)

            # Top-5 predicted tokens at final position
            logits = clean_out.logits[0, -1, :]
            top5_ids = torch.topk(logits, 5).indices.tolist()
            top5_tokens = tokenizer.convert_ids_to_tokens(top5_ids)

            # ── Corrupted run ──────────────────────────────────────────────
            corrupt_inputs = tokenizer(corrupt_prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                corrupt_out = model(**corrupt_inputs)

            corrupt_last_logits = corrupt_out.logits[0, -1, :]
            corrupt_hidden = {
                layer: corrupt_out.hidden_states[layer + 1][0].float().cpu().numpy()
                for layer in target_layers
            }

            # ── Attribution map ────────────────────────────────────────────
            # For each layer and token position (in clean run), compute norm of
            # (clean - corrupted_interpolated). Since sequences may differ in length,
            # we align from the END (both end with "assessment is:").
            causal_map: dict[str, dict] = {}
            clean_seq_len = clean_inputs["input_ids"].shape[1]
            corrupt_seq_len = corrupt_inputs["input_ids"].shape[1]

            for layer in target_layers:
                ch = clean_hidden[layer]     # (clean_len, D)
                crh = corrupt_hidden[layer]  # (corrupt_len, D)

                # Align from the end — shared suffix is "assessment is:"
                align_len = min(clean_seq_len, corrupt_seq_len)
                ch_aligned = ch[-align_len:]
                crh_aligned = crh[-align_len:]

                diff_norms = np.linalg.norm(ch_aligned - crh_aligned, axis=1)  # (align_len,)
                peak_pos = int(np.argmax(diff_norms))
                peak_effect = round(float(diff_norms[peak_pos]), 4)
                mean_effect = round(float(diff_norms.mean()), 4)

                causal_map[str(layer)] = {
                    "peak_position": peak_pos,
                    "peak_effect_size": peak_effect,
                    "mean_effect_size": mean_effect,
                    "effect_by_position": diff_norms.tolist(),
                }

            # Peak causal layer
            peak_layer = max(target_layers, key=lambda l: causal_map[str(l)]["peak_effect_size"])
            peak_pos = causal_map[str(peak_layer)]["peak_position"]

            entry = {
                "sctid": sctid,
                "preferred_term": term,
                "semantic_tag": concept.get("semantic_tag", ""),
                "clean_top5_tokens": top5_tokens,
                "peak_causal_layer": peak_layer,
                "peak_causal_position": peak_pos,
                "causal_map": causal_map,
            }
            results.append(entry)

            _log("RESULT", "concept_done", f"{term}",
                 sctid=sctid, peak_causal_layer=peak_layer,
                 peak_causal_position=peak_pos,
                 peak_effect=causal_map[str(peak_layer)]["peak_effect_size"],
                 clean_top1=top5_tokens[0] if top5_tokens else "")

            # Save per-concept file
            (out_dir / f"causal_map_{sctid}.json").write_text(json.dumps(entry, indent=2))

        except Exception as exc:
            _log("ERROR", "concept_failed", str(exc), sctid=sctid, term=term,
                 suggestion="Check GPU memory or prompt length")
            continue

        if (ci + 1) % 50 == 0:
            _log("PROGRESS", "batch_done", f"{ci+1}/{len(concepts)} concepts done",
                 elapsed_s=round(time.time() - t0, 1))

    # Aggregate summary
    if results:
        layer_peak_counts: dict[int, int] = {}
        for r in results:
            l = r["peak_causal_layer"]
            layer_peak_counts[l] = layer_peak_counts.get(l, 0) + 1

        best_layer = max(layer_peak_counts, key=layer_peak_counts.get)
        summary = {
            "n_concepts": len(results),
            "peak_causal_layer_distribution": layer_peak_counts,
            "most_common_peak_layer": best_layer,
            "recommendation": f"Causal signal peaks at layer {best_layer} for most concepts.",
        }
        (out_dir / "test_b_summary.json").write_text(json.dumps(summary, indent=2))
        _log("INFO", "done", "Test B complete",
             n_concepts=len(results), most_common_peak_layer=best_layer)
        vol.commit()
        return json.dumps(summary)

    return json.dumps({"status": "no_results"})


# ── Local entrypoint ──────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    strings_json: str = "snomed_5k_strings.json",
    n_concepts: int = 1000,
    dry_run: bool = False,
) -> None:
    concepts_path = Path(strings_json)
    if not concepts_path.exists():
        print(f"[ERROR] {concepts_path} not found", file=sys.stderr)
        sys.exit(1)

    concepts = json.loads(concepts_path.read_text(encoding="utf-8"))
    print(f"[INFO] Submitting Test B mediation for {min(n_concepts, len(concepts))} concepts")

    result_json = run_mediation.remote(
        json.dumps(concepts), n_concepts=n_concepts, dry_run=dry_run
    )
    data = json.loads(result_json)

    print("\n" + "=" * 55)
    if "most_common_peak_layer" in data:
        print(f"Peak causal layer   : {data['most_common_peak_layer']}")
        print(f"Layer distribution  : {data['peak_causal_layer_distribution']}")
        print(f"Recommendation      : {data['recommendation']}")
    print("=" * 55)
