"""
Test B — Causal Mediation (Domain-Agnostic).

Builds isolation prompts from ontology relationships (no concept name),
runs clean + corrupted inference on Gemma 2 9B, computes cosine distance
across layers to find where conceptual reasoning emerges.

Domain behaviour is fully controlled by a YAML config (default: clinical).
Any domain with a structured ontology can plug in — just supply a concepts
JSON that has a `relations` dict and a matching domain config.

Usage:
  modal run test_b_mediation.py
  modal run test_b_mediation.py --dry-run
  modal run test_b_mediation.py --n-concepts 50
  modal run test_b_mediation.py --domain-config domains/chemistry.yaml \\
                                --strings-json chebi_5k_strings.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

APP_NAME = "oc-lrt-test-b"
VOLUME_NAME = "oc-lrt-vol"
MODEL_ID = "google/gemma-2-9b"
LOCAL_ROOT = Path(__file__).parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.3.1", "transformers==4.42.4",
        "accelerate==0.31.0", "numpy==1.26.4", "pyyaml",
    )
)


# ── Domain-agnostic prompt builders ──────────────────────────────────────────

def build_isolation_prompt(concept: dict, domain_cfg: dict) -> str:
    """Build an isolation prompt using relation fields from the concept dict.

    Iterates prompt_relations in the domain config. Relations with `template`
    are primary fragments. Relations with only `fallback_template` are used
    only when no primary fragments exist (e.g. parent concepts as a last resort).
    The {relations} placeholder in prompt_prefix is filled with the fragments.
    """
    relations: dict = concept.get("relations", {})
    prompt_rels: dict = domain_cfg.get("prompt_relations", {})

    primary: list[str] = []
    fallbacks: list[str] = []

    for col_name, rel_cfg in prompt_rels.items():
        value = relations.get(col_name)
        if isinstance(value, list):
            value = value[0] if value else None
        elif isinstance(value, str) and "|" in value:
            value = value.split("|")[0].strip()
        if not value:
            continue
        value_str = str(value).lower()

        if "template" in rel_cfg:
            primary.append(rel_cfg["template"].format(value=value_str))
        elif "fallback_template" in rel_cfg:
            fallbacks.append(rel_cfg["fallback_template"].format(value=value_str))

    parts = primary if primary else (fallbacks[:1] if fallbacks else ["with unspecified presentation"])
    relations_str = ", ".join(parts)
    prefix: str = domain_cfg.get("prompt_prefix", "The concept described by {relations} is:")
    return prefix.format(relations=relations_str)


def build_neutral_prompt(domain_cfg: dict) -> str:
    return domain_cfg.get("neutral_prompt", "The concept with unspecified properties is:")


# ── Modal function ────────────────────────────────────────────────────────────

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
)
def run_mediation(
    concepts_json: str,
    domain_cfg_yaml: str,
    n_concepts: int = 1000,
    dry_run: bool = False,
) -> str:
    import os, time, datetime
    import yaml
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    def _log(level, step, msg, **kw):
        rec = {"ts": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
               "level": level, "module": "test_b", "step": step, "msg": msg}
        rec.update(kw)
        print(json.dumps(rec), file=sys.stderr, flush=True)

    domain_cfg: dict = yaml.safe_load(domain_cfg_yaml)
    domain_name: str = domain_cfg.get("name", "unknown")
    scoreable_tags: list[str] = domain_cfg.get("scoreable_tags", [])
    id_col: str = domain_cfg.get("ontology", {}).get("id_column", "sctid")
    term_col: str = domain_cfg.get("ontology", {}).get("term_column", "preferred_term")
    tag_col: str = domain_cfg.get("ontology", {}).get("tag_column", "semantic_tag")

    all_concepts: list[dict] = json.loads(concepts_json)
    if scoreable_tags:
        concepts = [c for c in all_concepts if c.get(tag_col, "") in scoreable_tags][:n_concepts]
    else:
        concepts = all_concepts[:n_concepts]

    _log("INFO", "init",
         f"Domain: {domain_name} | {len(concepts)} concepts | tags: {scoreable_tags}")

    if dry_run:
        for c in concepts[:3]:
            clean = build_isolation_prompt(c, domain_cfg)
            neutral = build_neutral_prompt(domain_cfg)
            _log("INFO", "dry_run_clean", clean[:200])
            _log("INFO", "dry_run_neutral", neutral[:200])
        return json.dumps({"status": "dry_run", "domain": domain_name, "n_concepts": len(concepts)})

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
         elapsed_s=round(time.time() - t0, 1), n_layers=n_layers,
         gpu_mem_gb=round(torch.cuda.memory_allocated() / 1e9, 1))

    target_layers = [20, 22, 24, 26, 28, 30]

    def _to_numpy(hs_tuple):
        t = hs_tuple[0].float()
        t = torch.nan_to_num(t, nan=0.0, posinf=1e4, neginf=-1e4)
        return t.clamp(-1e4, 1e4).cpu().numpy()

    # Pre-compute neutral (corrupted) run — identical for every concept
    neutral_prompt = build_neutral_prompt(domain_cfg)
    neutral_inputs = tokenizer(neutral_prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        neutral_out = model(**neutral_inputs)
    corrupt_hidden: dict[int, np.ndarray] = {
        layer: _to_numpy(neutral_out.hidden_states[layer + 1])
        for layer in target_layers
    }
    _log("INFO", "neutral_run", "Neutral (corrupted) hidden states pre-computed")

    results: list[dict] = []
    out_dir = Path("/vol/results/test_b")
    out_dir.mkdir(parents=True, exist_ok=True)

    for ci, concept in enumerate(concepts):
        concept_id = concept.get(id_col, str(ci))
        term = concept.get(term_col, "unknown")
        clean_prompt = build_isolation_prompt(concept, domain_cfg)

        try:
            clean_inputs = tokenizer(clean_prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                clean_out = model(**clean_inputs)

            clean_hidden: dict[int, np.ndarray] = {
                layer: _to_numpy(clean_out.hidden_states[layer + 1])
                for layer in target_layers
            }

            top5_ids = torch.topk(clean_out.logits[0, -1, :], 5).indices.tolist()
            top5_tokens = tokenizer.convert_ids_to_tokens(top5_ids)

            # Both prompts share the same suffix text so last-token comparison
            # is a fair, scale-invariant causal signal across layers.
            causal_map: dict[str, dict] = {}
            for layer in target_layers:
                ch_last = clean_hidden[layer][-1]
                crh_last = corrupt_hidden[layer][-1]
                diff = ch_last - crh_last
                effect = round(float(np.linalg.norm(diff)), 4)
                cn = np.linalg.norm(ch_last) + 1e-8
                rn = np.linalg.norm(crh_last) + 1e-8
                cos_dist = round(1.0 - float(np.dot(ch_last / cn, crh_last / rn)), 4)
                causal_map[str(layer)] = {
                    "last_token_effect_norm": effect,
                    "last_token_cos_dist": cos_dist,
                }

            peak_layer = max(target_layers,
                             key=lambda l: causal_map[str(l)]["last_token_cos_dist"])

            entry = {
                id_col: concept_id,
                "preferred_term": term,
                tag_col: concept.get(tag_col, ""),
                "domain": domain_name,
                "clean_top5_tokens": top5_tokens,
                "peak_causal_layer": peak_layer,
                "causal_map": causal_map,
            }
            results.append(entry)

            cos_by_layer = {l: causal_map[str(l)]["last_token_cos_dist"] for l in target_layers}
            baseline = cos_by_layer[20]
            inflection_layer = next(
                (l for l in target_layers[1:] if cos_by_layer[l] > 1.5 * baseline),
                peak_layer,
            )
            _log("RESULT", "concept_done", term,
                 concept_id=concept_id,
                 peak_causal_layer=peak_layer,
                 inflection_layer=inflection_layer,
                 cos_by_layer=cos_by_layer,
                 peak_cos_dist=causal_map[str(peak_layer)]["last_token_cos_dist"],
                 clean_top1=top5_tokens[0] if top5_tokens else "")

            (out_dir / f"causal_map_{concept_id}.json").write_text(json.dumps(entry, indent=2))

        except Exception as exc:
            _log("ERROR", "concept_failed", str(exc), concept_id=concept_id, term=term)
            continue

        if (ci + 1) % 50 == 0:
            _log("PROGRESS", "batch_done", f"{ci+1}/{len(concepts)} done",
                 elapsed_s=round(time.time() - t0, 1))

    if results:
        layer_peak_counts: dict[int, int] = {}
        for r in results:
            lyr = r["peak_causal_layer"]
            layer_peak_counts[lyr] = layer_peak_counts.get(lyr, 0) + 1

        best_layer = max(layer_peak_counts, key=layer_peak_counts.get)
        summary = {
            "domain": domain_name,
            "n_concepts": len(results),
            "peak_causal_layer_distribution": layer_peak_counts,
            "most_common_peak_layer": best_layer,
            "recommendation": (
                f"Causal signal peaks at layer {best_layer} "
                f"for most {domain_name} concepts."
            ),
        }
        (out_dir / f"test_b_summary_{domain_name}.json").write_text(json.dumps(summary, indent=2))
        _log("INFO", "done", "Test B complete",
             domain=domain_name, n_concepts=len(results), most_common_peak_layer=best_layer)
        vol.commit()
        return json.dumps(summary)

    return json.dumps({"status": "no_results", "domain": domain_name})


# ── Local entrypoint ──────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    strings_json: str = "snomed_5k_strings.json",
    domain_config: str = "domains/clinical.yaml",
    n_concepts: int = 1000,
    dry_run: bool = False,
) -> None:
    import yaml

    concepts_path = Path(strings_json) if Path(strings_json).is_absolute() else LOCAL_ROOT / strings_json
    domain_cfg_path = Path(domain_config) if Path(domain_config).is_absolute() else LOCAL_ROOT / domain_config

    if not concepts_path.exists():
        print(f"[ERROR] {concepts_path} not found", file=sys.stderr)
        sys.exit(1)
    if not domain_cfg_path.exists():
        print(f"[ERROR] {domain_cfg_path} not found", file=sys.stderr)
        sys.exit(1)

    domain_cfg_yaml = domain_cfg_path.read_text(encoding="utf-8")
    domain_name = yaml.safe_load(domain_cfg_yaml).get("name", "unknown")
    concepts = json.loads(concepts_path.read_text(encoding="utf-8"))

    print(f"[INFO] Domain: {domain_name} | Submitting {min(n_concepts, len(concepts))} concepts")

    result_json = run_mediation.remote(
        json.dumps(concepts),
        domain_cfg_yaml=domain_cfg_yaml,
        n_concepts=n_concepts,
        dry_run=dry_run,
    )
    data = json.loads(result_json)

    print("\n" + "=" * 55)
    if "most_common_peak_layer" in data:
        print(f"Domain              : {data.get('domain', '?')}")
        print(f"Peak causal layer   : {data['most_common_peak_layer']}")
        print(f"Layer distribution  : {data['peak_causal_layer_distribution']}")
        print(f"Recommendation      : {data['recommendation']}")
    else:
        print(f"Status: {data}")
    print("=" * 55)
