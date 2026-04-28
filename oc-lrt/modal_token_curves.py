"""
Diagnostic: per-token SNOMED similarity curves at layer 26.

Fits a linear projection W: residual_stream(3584) → SNOMED_embedding_space(3072)
using the existing last-token isolation extractions, then sweeps it across every
token position of the isolation prompt for N concepts.

If alignment exists temporally (not just at the last token), the cosine similarity
curve should rise at clinically relevant tokens and peak near symptom keywords —
rather than being flat noise.

Usage:
    modal run oc-lrt/modal_token_curves.py
    modal run oc-lrt/modal_token_curves.py --n-concepts 20 --fmt structured
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME  = "oc-lrt-token-curves"
VOL_NAME  = "oc-lrt-vol"
HF_CACHE  = "/vol/hf_cache"
LAYER     = 26
LOCAL_ROOT = Path(__file__).parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.3.1", "numpy==1.26.4",
        "transformers==4.42.4", "accelerate==0.31.0",
        "sentencepiece==0.2.0",
    )
)


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def compute_token_curves(concepts: list[dict], fmt: str = "clinical") -> list[dict]:
    """
    For each concept, run the isolation prompt through Gemma 2 9B, capture
    layer-26 hidden states at ALL token positions, project to SNOMED embedding
    space via a linear map W fitted on the existing last-token extractions, and
    return the per-token cosine similarity to the target concept embedding.
    """
    import sys, os, datetime
    import torch
    import numpy as np

    os.environ["HF_HOME"] = HF_CACHE
    os.environ["TRANSFORMERS_CACHE"] = HF_CACHE

    def log(msg, **kw):
        print(json.dumps({"ts": datetime.datetime.utcnow().isoformat() + "Z",
                          "msg": msg, **kw}), file=sys.stderr, flush=True)

    from transformers import AutoTokenizer, AutoModelForCausalLM

    # ── Model ────────────────────────────────────────────────────────────────
    MODEL = "google/gemma-2-9b"
    hf_token = os.environ.get("HF_TOKEN")
    log("Loading Gemma 2 9B")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager", token=hf_token,
    )
    model.eval()
    log("Model loaded")

    # ── SNOMED embeddings ────────────────────────────────────────────────────
    D_raw = np.load(f"/vol/embeddings_5k/embeddings_{fmt}.npy").astype(np.float32)
    D_raw = np.nan_to_num(D_raw)
    D_n = D_raw / (np.linalg.norm(D_raw, axis=1, keepdims=True) + 1e-8)  # (5000, 3072)
    log("Embeddings loaded", fmt=fmt, shape=list(D_n.shape))

    # ── Fit linear projection W on existing last-token extractions ───────────
    # W: (3584, 3072) maps normalized residual stream → SNOMED embedding space.
    # Fitted on last-token isolation extractions — same data the SCM-AE trained on.
    H_raw = np.load("/vol/extractions_5k_iso/layer_26.npy").astype(np.float32)
    H_raw = np.nan_to_num(H_raw, nan=0.0, posinf=0.0, neginf=0.0)
    H_n = H_raw / (np.linalg.norm(H_raw, axis=1, keepdims=True) + 1e-8)  # (5000, 3584)

    log("Fitting linear projection W (least-squares, 5000 × 3584 → 3072)")
    W, _, _, _ = np.linalg.lstsq(H_n, D_n, rcond=None)
    W = W.astype(np.float32)

    # Sanity: avg cosine similarity of last-token projections to their target concept
    P = H_n @ W
    P_n = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-8)
    sanity = float(np.mean([(P_n[i] * D_n[i]).sum() for i in range(len(D_n))]))
    log("Projection sanity (last-token → target cos-sim)", avg=round(sanity, 4))

    W_t   = torch.tensor(W,   device="cuda", dtype=torch.float32)
    D_n_t = torch.tensor(D_n, device="cuda", dtype=torch.float32)

    # ── Helpers ──────────────────────────────────────────────────────────────
    def first_val(v):
        if not v: return ""
        if isinstance(v, list): return v[0] if v else ""
        if isinstance(v, str) and "|" in v: return v.split("|")[0].strip()
        return str(v)

    def build_prompt(relations: dict) -> str:
        site  = first_val(relations.get("finding_site",    "")).lower()
        morph = first_val(relations.get("assoc_morphology","")).lower()
        cause = first_val(relations.get("causative_agent", "")).lower()
        parts = []
        if morph:  parts.append(f"presenting with {morph}")
        if site:   parts.append(f"affecting the {site}")
        if cause:  parts.append(f"caused by {cause}")
        return "The patient is " + (", ".join(parts) or "presenting with unspecified symptoms") + ":"

    # ── Per-concept curves ───────────────────────────────────────────────────
    results = []
    for c in concepts:
        idx    = c["idx"]
        name   = c["name"]
        prompt = build_prompt(c.get("relations", {}))
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        tokens = [tokenizer.decode([t]) for t in inputs["input_ids"][0].tolist()]

        # Capture FULL sequence hidden state at layer 26 (not just last token)
        captured = {}
        def _hook(module, inp, output, _cap=captured):
            h = output[0][0].detach().float()                          # (seq_len, 3584)
            h = torch.nan_to_num(h, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
            _cap["h"] = h

        handle = model.model.layers[LAYER].register_forward_hook(_hook)
        with torch.no_grad():
            model(**inputs)
        handle.remove()

        h_seq   = captured["h"]                                        # (seq_len, 3584)
        h_seq_n = h_seq / (h_seq.norm(dim=-1, keepdim=True) + 1e-8)   # normalized

        h_proj   = h_seq_n @ W_t                                       # (seq_len, 3072)
        h_proj_n = h_proj / (h_proj.norm(dim=-1, keepdim=True) + 1e-8)

        # Cosine similarity to the TARGET concept at each token position
        sim_curve = (h_proj_n @ D_n_t[idx]).cpu().float().numpy().tolist()  # (seq_len,)

        # Top-5 concepts at the LAST token position (for retrieval comparison)
        sims_all = (D_n_t @ h_proj_n[-1]).cpu().float().numpy()
        top5_idx = np.argsort(sims_all)[-5:][::-1].tolist()
        top5_sim = [float(sims_all[i]) for i in top5_idx]

        peak_pos = int(np.argmax(sim_curve))
        log(f"Done: {name}",
            prompt=prompt,
            peak_sim=round(float(max(sim_curve)), 4),
            peak_tok=repr(tokens[peak_pos]) if peak_pos < len(tokens) else "?",
            last_sim=round(float(sim_curve[-1]), 4))

        results.append({
            "idx":      idx,
            "name":     name,
            "prompt":   prompt,
            "tokens":   tokens,
            "sim_curve": sim_curve,
            "top5_idx": top5_idx,
            "top5_sim": top5_sim,
        })

    return results


@app.local_entrypoint()
def main(n_concepts: int = 10, fmt: str = "clinical") -> None:
    strings_path = LOCAL_ROOT / "snomed_5k_strings.json"
    if not strings_path.exists():
        raise FileNotFoundError(f"Missing {strings_path} — run snomed_strings.py first")

    all_concepts = json.loads(strings_path.read_text())

    # Select disorders/findings that have BOTH finding_site AND morphology
    # — these produce the richest isolation prompts and are most likely to show
    # temporal alignment if it exists.
    selected = []
    for i, c in enumerate(all_concepts):
        r = c.get("relations", {})
        if (c.get("semantic_tag") in ("disorder", "finding")
                and r.get("finding_site")
                and r.get("assoc_morphology")):
            c["idx"] = i
            c["name"] = c.get("preferred_term", c.get("name", f"concept_{i}"))
            selected.append(c)
        if len(selected) == n_concepts:
            break

    print(f"[INFO] Per-token curves: {len(selected)} concepts, fmt={fmt}, layer={LAYER}")
    for c in selected:
        r = c.get("relations", {})
        site  = (r.get("finding_site",    "") or "").split("|")[0][:30]
        morph = (r.get("assoc_morphology","") or "").split("|")[0][:30]
        print(f"  [{c['idx']:4d}] {c['name'][:50]:<50s}  site={site:<30s}  morph={morph}")

    results = compute_token_curves.remote(selected, fmt=fmt)

    out = LOCAL_ROOT / "results" / "token_curves.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved → {out}")

    # ── ASCII visualization ──────────────────────────────────────────────────
    print("\n" + "=" * 72)
    for r in results:
        curve  = r["sim_curve"]
        toks   = r["tokens"]
        peak_i = int(curve.index(max(curve)))
        peak_v = max(curve)

        print(f"\n[{r['idx']:4d}] {r['name']}")
        print(f"  Prompt : {r['prompt']}")
        print(f"  Peak   : {peak_v:.4f} at pos {peak_i} → {repr(toks[peak_i]) if peak_i < len(toks) else '?'}")
        print(f"  Last   : {curve[-1]:.4f}")
        print()

        for tok, sim in zip(toks, curve):
            bar = max(0, int(sim * 60))
            mark = " ◄ peak" if sim == peak_v else ""
            print(f"  {repr(tok):25s}  {sim:+.4f}  {'█' * bar}{mark}")
        print()
