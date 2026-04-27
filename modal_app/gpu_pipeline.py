"""Modal app: GPU generate+trace and CPU align+score endpoints."""

from __future__ import annotations

from pathlib import Path
import json
import logging
import time
from typing import Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rheo")

import modal
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .model_config import (
    BACKEND,
    DTYPE,
    GPU_TYPE,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_SHORT_NAME,
    TRANSCODER_SET,
    ATTR_BATCH_SIZE,
    MAX_FEATURE_NODES,
    ATTR_OFFLOAD,
    FEATURE_LABEL_REPO,
    FEATURE_LABEL_FILES,
    NEURONPEDIA_MODEL_ID,
    NEURONPEDIA_SOURCE_ID,
    NEURONPEDIA_SOURCE_BY_LAYER,
    DEPLOY_TAG,
    FORCE_ANCHORS,
)
from .segmentation import segment_response

ROOT = Path(__file__).resolve().parent
KG_PATH = ROOT / "domain_kg.json"


def _dtype_from_config() -> torch.dtype:
    dtype = str(DTYPE).lower()
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float32":
        return torch.float32
    return torch.float16


def _gpu_from_config() -> str:
    # Modal GPU string mapping. A10G -> A10 per Modal's naming convention.
    gpu_type = str(GPU_TYPE).upper()
    if gpu_type == "A10G":
        return "A10"
    if gpu_type == "A100":
        return "A100-40GB"
    return gpu_type


def _cast_attention_buffers(model, dtype: torch.dtype, device: torch.device) -> None:
    # TransformerLens may keep attention buffers (mask/rotary) in float32.
    # Force them to the target dtype to avoid Half/Float matmul mismatches.
    if dtype == torch.float32:
        return
    if not hasattr(model, "blocks"):
        return
    for block in model.blocks:
        attn = getattr(block, "attn", None)
        if attn is None:
            continue
        for name in ("mask", "rotary_sin", "rotary_cos"):
            buf = getattr(attn, name, None)
            if torch.is_tensor(buf):
                setattr(attn, name, buf.to(device=device, dtype=dtype))


gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "nnsight",
        "einops",
        "numpy",
        "fastapi[standard]",
    )
    .run_commands("pip install git+https://github.com/decoderesearch/circuit-tracer.git")
    .env({"HF_HOME": "/cache/huggingface", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "sentence-transformers",
        "networkx",
        "numpy",
        "scipy",
        "scikit-learn",
        "huggingface_hub",
        "httpx",          # concurrent Neuronpedia label fetching
        "fastapi[standard]",
    )
    .env({"HF_HOME": "/cache/huggingface"})
)

app = modal.App("grounding-spectrum")
vol = modal.Volume.from_name("model-cache", create_if_missing=True)


@app.cls(
    gpu=_gpu_from_config(),
    timeout=60 * 60,
    scaledown_window=10 * 60,
    volumes={"/cache": vol},
    image=gpu_image,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class TracingService:
    def __init__(self) -> None:
        self.dtype = _dtype_from_config()
        self.device = torch.device("cuda")
        self._tokenizer = None
        self._generator = None
        self._tracer = None
        self._attribute = None
        self._kg_labels: List[str] = []

    @modal.enter()
    def load(self) -> None:
        from circuit_tracer import ReplacementModel, attribute  # type: ignore

        log.info("TracingService.load() started — model=%s dtype=%s device=%s", MODEL_ID, self.dtype, self.device)
        t0 = time.time()

        kg_data = json.loads(Path(KG_PATH).read_text(encoding="utf-8"))
        self._kg_labels = [n.get("label", "") for n in kg_data.get("nodes", []) if n.get("label")]
        log.info("KG loaded: %d labels", len(self._kg_labels))

        log.info("Loading ReplacementModel + transcoders...")
        self._tracer = ReplacementModel.from_pretrained(
            MODEL_ID,
            TRANSCODER_SET,
            backend=BACKEND,
            device=self.device,
            dtype=self.dtype,
            lazy_encoder=True,
            lazy_decoder=True,
        )
        self._tracer = self._tracer.to(self.device)
        self._tracer = self._tracer.to(self.dtype)
        if hasattr(self._tracer, "cfg"):
            self._tracer.cfg.dtype = self.dtype
            self._tracer.cfg.device = self.device
        self._tracer.eval()
        self._attribute = attribute
        log.info("ReplacementModel ready (%.1fs)", time.time() - t0)

        from transformers import AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        log.info("Tokenizer loaded")

        if BACKEND != "transformerlens":
            from transformers import AutoModelForCausalLM
            self._generator = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                dtype=self.dtype,
                device_map="cuda",
            )
            log.info("Separate generator loaded")

        log.info("TracingService.load() complete (%.1fs total)", time.time() - t0)

    def _format_prompt(self, prompt: str) -> str:
        """Wrap prompt in the model's chat template if one exists (IT models).
        Returns the raw prompt unchanged for base models without a template."""
        if self._tokenizer is None:
            return prompt
        tmpl = getattr(self._tokenizer, "chat_template", None)
        if not tmpl:
            return prompt
        try:
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt

    @staticmethod
    def _strip_it_response(generated: str, formatted_prompt: str) -> str:
        """Extract only the model's completion from a full IT-model output string."""
        # Prefer stripping the exact formatted prefix (most reliable).
        if generated.startswith(formatted_prompt):
            tail = generated[len(formatted_prompt):]
        # Fallback: Gemma IT always marks the model turn this way.
        elif "<start_of_turn>model\n" in generated:
            tail = generated.split("<start_of_turn>model\n")[-1]
        else:
            tail = generated
        # Remove trailing end-of-turn token if the model included it.
        tail = tail.split("<end_of_turn>")[0]
        return tail.strip()

    def _generate(self, prompt: str) -> tuple[str, str]:
        """Generate a completion for *prompt*.

        Returns (response_text, full_sequence) where:
          - response_text  — only the model's completion (for the API response)
          - full_sequence  — formatted_prompt + response (for circuit attribution)
        """
        formatted = self._format_prompt(prompt)

        if BACKEND == "transformerlens":
            assert self._tracer is not None
            generated = self._tracer.generate(
                formatted,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                return_type="str",
            )
            raw = generated if isinstance(generated, str) else str(generated)
            response = self._strip_it_response(raw, formatted)
            return response, (formatted + response)

        assert self._tokenizer is not None
        assert self._generator is not None
        inputs = self._tokenizer(formatted, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self._generator.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        # Decode only the newly generated tokens (never the prompt).
        response = self._tokenizer.decode(
            output[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()
        return response, (formatted + response)

    def _single_token_variants(self, term: str) -> List[str]:
        if self._tokenizer is None:
            return []
        candidates = [
            term,
            f" {term}",
            term.lower(),
            f" {term.lower()}",
        ]
        out: List[str] = []
        for cand in candidates:
            token_ids = self._tokenizer.encode(cand, add_special_tokens=False)
            if len(token_ids) == 1:
                out.append(cand)
        return out

    def _find_response_content_tokens(self, response: str, limit: int = 2) -> List[str]:
        """Pick the first `limit` significant single-token words from the generated response.
        Uses the actual model output, not KG anchor matching."""
        if self._tokenizer is None:
            return []
        _SKIP = {
            'the','a','an','is','are','was','were','be','been','have','has','had',
            'do','does','did','will','would','could','should','may','might','can',
            'to','of','in','for','on','with','at','by','from','as','and','or','but',
            'not','it','its','this','that','here','there','so','if','when','then',
            'likely','following','important','patient','medical','condition','also',
            'diagnosis','management','recommended','attention','immediate','serious',
            'situation','breakdown','hallmark','common','sign','body','level','high',
        }
        token_ids = self._tokenizer.encode(response, add_special_tokens=False)
        seen: set = set()
        result: List[str] = []
        for tid in token_ids:
            raw = self._tokenizer.decode([tid])
            clean = raw.strip(' *:\n\t')
            low = clean.lower()
            if len(clean) < 4 or low in _SKIP or not clean.replace('-', '').isalpha():
                continue
            if low in seen:
                continue
            for variant in [raw, f" {clean}"]:
                ids = self._tokenizer.encode(variant, add_special_tokens=False)
                if len(ids) == 1:
                    seen.add(low)
                    result.append(variant)
                    break
            if len(result) >= limit:
                break
        return result

    def _log_cuda(self, stage: str) -> None:
        if not torch.cuda.is_available():
            return
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(
            f"[cuda:{stage}] allocated={allocated:.1f}MiB reserved={reserved:.1f}MiB max={max_alloc:.1f}MiB"
        )

    @modal.method()
    def generate_and_trace(self, prompt: str, top_k: int = 12) -> Dict:
        assert self._tracer is not None
        assert self._attribute is not None
        log.info("generate_and_trace() start — prompt_len=%d top_k=%d", len(prompt), top_k)
        t0 = time.time()

        log.info("Generating response...")
        response, full_text = self._generate(prompt)
        log.info("Generation done (%.1fs) — response_len=%d", time.time() - t0, len(response))
        anchors = self._find_response_content_tokens(response, limit=2)
        traced_tokens: List[Dict] = []

        log.info("Anchors resolved: %s", anchors or "(none — full-graph attribution)")

        if not anchors:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            self._log_cuda("before_attribute")
            log.info("Running full-graph attribution (batch_size=%d max_nodes=%d)", ATTR_BATCH_SIZE, MAX_FEATURE_NODES)
            ta = time.time()
            graph = self._attribute(
                prompt=full_text,
                model=self._tracer,
                batch_size=ATTR_BATCH_SIZE,
                max_n_logits=1,
                max_feature_nodes=MAX_FEATURE_NODES,
                offload=ATTR_OFFLOAD,
            )
            self._log_cuda("after_attribute")
            features = self._extract_features(graph, top_k)
            log.info("Attribution done (%.1fs) — features=%d", time.time() - ta, len(features))
            traced_tokens.append({"token": None, "position": None, "features": features})
        else:
            for i, term in enumerate(anchors):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                self._log_cuda("before_attribute")
                log.info("Attribution [%d/%d] target=%r (batch_size=%d max_nodes=%d)",
                         i + 1, len(anchors), term, ATTR_BATCH_SIZE, MAX_FEATURE_NODES)
                ta = time.time()
                graph = self._attribute(
                    prompt=full_text,
                    model=self._tracer,
                    attribution_targets=[term],
                    batch_size=ATTR_BATCH_SIZE,
                    max_n_logits=1,
                    max_feature_nodes=MAX_FEATURE_NODES,
                    offload=ATTR_OFFLOAD,
                )
                self._log_cuda("after_attribute")
                features = self._extract_features(graph, top_k)
                log.info("Attribution [%d/%d] done (%.1fs) — features=%d", i + 1, len(anchors), time.time() - ta, len(features))
                traced_tokens.append({"token": term, "position": None, "features": features})

        log.info("generate_and_trace() complete (%.1fs total) — traced_tokens=%d", time.time() - t0, len(traced_tokens))
        return {
            "prompt": prompt,
            "response_text": response,
            "model_used": MODEL_SHORT_NAME,
            "traced_tokens": traced_tokens,
        }

    def _extract_features(self, graph, top_k: int) -> List[Dict]:
        active = graph.active_features
        activations = graph.activation_values
        # Align activations with selected features if provided.
        if hasattr(graph, "selected_features") and graph.selected_features is not None:
            try:
                active = active[graph.selected_features]
                activations = activations[graph.selected_features]
            except Exception:
                pass
        if activations.numel() == 0 or active.numel() == 0:
            return []
        # Ensure we don't index beyond the available active features.
        k = min(top_k, activations.numel(), active.shape[0])
        vals, idxs = torch.topk(activations, k=k)
        features: List[Dict] = []
        for rank, idx in enumerate(idxs.tolist()):
            layer, pos, feat_idx = active[idx].tolist()
            label = _feature_label_from_graph(graph, int(layer), int(feat_idx))
            features.append(
                {
                    "feature_id": f"{MODEL_SHORT_NAME}:{layer}:{feat_idx}",
                    "model": MODEL_SHORT_NAME,
                    "layer": int(layer),
                    "index": int(feat_idx),
                    "label": label or f"Feature L{layer} #{feat_idx}",
                    "activation": float(vals[rank].item()),
                    "position": int(pos),
                    "top_examples": [],
                }
            )
        return features


def _feature_label_from_graph(graph, layer: int, feat_idx: int) -> str | None:
    # Try to pull richer labels/metadata if the graph exposes them.
    for attr in ("feature_metadata", "feature_labels", "feature_descriptions", "feature_info"):
        meta = getattr(graph, attr, None)
        if isinstance(meta, dict):
            for key in (f"{layer}:{feat_idx}", (layer, feat_idx), feat_idx):
                if key in meta:
                    val = meta[key]
                    if isinstance(val, dict):
                        return val.get("label") or val.get("description")
                    if isinstance(val, str):
                        return val
    return None


@app.cls(
    gpu=None,
    timeout=60 * 20,
    scaledown_window=10 * 60,
    volumes={"/cache": vol},
    image=cpu_image,
)
class AlignmentService:
    def __init__(self) -> None:
        self.kg = None

    @modal.method()
    def align_and_score(self, payload: Dict) -> Dict:
        from .alignment import align_features
        from .grounding import compute_grounding
        from .kg import DomainKG
        from .feature_labels import (
            load_label_map_from_hf,
            get_label_from_map,
            enrich_features_with_labels,
        )

        log.info("align_and_score() start")
        t0 = time.time()

        if self.kg is None:
            log.info("Loading DomainKG + embeddings...")
            self.kg = DomainKG(KG_PATH)
            self.kg.ensure_embeddings()
            log.info("KG ready")

        prompt = payload.get("prompt", "")
        response_text = payload.get("response_text", "")
        traced_tokens = payload.get("traced_tokens", [])
        threshold = float(payload.get("threshold", 0.45))
        log.info("Payload: response_len=%d traced_tokens=%d threshold=%.2f",
                 len(response_text), len(traced_tokens), threshold)

        kg_labels = [n.label for n in self.kg.all_nodes()]
        segments = segment_response(response_text, kg_labels)

        segment_results = []
        aligned_node_ids: set[str] = set()
        anchor_node_ids: set[str] = set()
        text_seed_node_ids: set[str] = set()
        kg_matrix, kg_ids = self.kg.embedding_matrix()
        for seg in segments:
            features = []
            for traced in traced_tokens:
                token = (traced.get("token") or "").lower()
                if not token:
                    features.extend(traced.get("features", []))
                    continue
                if token in seg.text.lower():
                    features.extend(traced.get("features", []))

            # Enrich feature labels: HF map first, then Neuronpedia batch (concurrent + disk-cached).
            label_map = load_label_map_from_hf(FEATURE_LABEL_REPO, FEATURE_LABEL_FILES)
            for f in features:
                if f.get("label", "").startswith("Feature L"):
                    lbl = get_label_from_map(label_map, f.get("layer"), f.get("index"))
                    if lbl:
                        f["label"] = lbl
                        f["label_source"] = "hf_map"
                else:
                    f.setdefault("label_source", "embedded")

            enrich_features_with_labels(
                features,
                model_id=NEURONPEDIA_MODEL_ID,
                source_by_layer=NEURONPEDIA_SOURCE_BY_LAYER,
                fallback_source_id=NEURONPEDIA_SOURCE_ID,
            )

            # Build alignment text per feature. Do NOT include anchor tokens,
            # otherwise every feature collapses onto the anchor KG node.
            for f in features:
                base = f.get("label", "")
                if base.startswith("Feature L"):
                    base = ""
                # If no usable label, fall back to segment label only.
                f["alignment_text"] = base or seg.label or f.get("label", "")

            alignments, _ = align_features(features, self.kg, threshold=threshold)
            grounding = compute_grounding(alignments, self.kg.graph)

            interpretation = _interpret_segment(seg.label, grounding["score"], grounding["alignment_rate"])

            for a in alignments:
                if a.get("aligned") and a.get("kg_node_id"):
                    aligned_node_ids.add(a["kg_node_id"])
            # Map anchor tokens directly to KG nodes (label match) for fallback visualization.
            for anchor in seg.anchor_tokens:
                for node in self.kg.nodes.values():  # type: ignore[union-attr]
                    if node.label.lower() == anchor.lower():
                        anchor_node_ids.add(node.id)
            # Text-to-KG seeds: use the segment text to find top related KG nodes
            # purely for visualization context (does not affect grounding score).
            if seg.text:
                from sklearn.metrics.pairwise import cosine_similarity

                seg_vec = self.kg.encode([seg.text], normalize_embeddings=True)
                sims = cosine_similarity(seg_vec, kg_matrix)[0]
                top_idx = sims.argsort()[-3:][::-1]
                for idx in top_idx:
                    text_seed_node_ids.add(kg_ids[int(idx)])

            segment_results.append(
                {
                    "id": seg.id,
                    "text": seg.text,
                    "label": seg.label,
                    "anchor_tokens": seg.anchor_tokens,
                    "features": features,
                    "alignments": alignments,
                    "grounding_score": grounding["score"],
                    "grounding_entropy": grounding["entropy"],
                    "kg_path": [],
                    "interpretation": interpretation,
                }
            )

        aggregate = (
            float(sum(s["grounding_score"] for s in segment_results) / len(segment_results))
            if segment_results
            else 0.0
        )
        log.info("Segments scored: count=%d aggregate_grounding=%.3f", len(segment_results), aggregate)

        kg_nodes = []
        kg_edges = []
        if self.kg is not None:
            seed_nodes = set(aligned_node_ids) or set(anchor_node_ids) or set(text_seed_node_ids)
            # If still empty, include a tiny fallback around most frequent KG labels by similarity.
            if not seed_nodes and segment_results:
                for seg in segment_results:
                    for a in seg["alignments"]:
                        if a.get("kg_node_id"):
                            seed_nodes.add(a["kg_node_id"])
                    if len(seed_nodes) >= 5:
                        break
            if not seed_nodes:
                # As a last resort, include a small fixed slice of KG nodes.
                seed_nodes = set(list(self.kg.nodes.keys())[:8])

            # Pull a 1-hop neighborhood for context.
            neighborhood = set()
            for nid in seed_nodes:
                neighborhood.add(nid)
                for n in self.kg.graph.predecessors(nid):
                    neighborhood.add(n)
                for n in self.kg.graph.successors(nid):
                    neighborhood.add(n)
            for nid in neighborhood:
                node = self.kg.nodes.get(nid)
                if node:
                    kg_nodes.append(
                        {
                            "id": node.id,
                            "label": node.label,
                            "type": node.type,
                            "ontology_code": node.ontology_code,
                            "description": node.description,
                        }
                    )
            for u, v, data in self.kg.graph.edges(data=True):
                if u in neighborhood and v in neighborhood:
                    kg_edges.append({"source": u, "target": v, "relation": data.get("relation", "related_to")})

        log.info("align_and_score() complete (%.1fs) — kg_nodes=%d kg_edges=%d",
                 time.time() - t0, len(kg_nodes), len(kg_edges))
        return {
            "prompt": prompt,
            "response_text": response_text,
            "segments": segment_results,
            "aggregate_grounding": aggregate,
            "model_used": payload.get("model_used", MODEL_SHORT_NAME),
            "kg_nodes": kg_nodes,
            "kg_edges": kg_edges,
        }


def _interpret_segment(label: str, score: float, alignment_rate: float) -> str:
    if score >= 0.75:
        return f"{label} segment is strongly grounded with high feature alignment."
    if score >= 0.45:
        return f"{label} segment shows partial grounding; verify clinically."
    if alignment_rate == 0:
        return f"{label} segment shows weak grounding with no aligned features."
    return f"{label} segment shows weak grounding; features are diffuse."


web_app = FastAPI()
web_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@web_app.post("/generate")
async def generate(payload: Dict) -> Dict:
    prompt = payload.get("prompt", "")
    top_k = int(payload.get("top_k", 12))
    log.info("POST /generate — prompt_len=%d top_k=%d", len(prompt), top_k)
    t0 = time.time()
    result = await TracingService().generate_and_trace.remote.aio(prompt, top_k)  # type: ignore[return-value]
    log.info("POST /generate done (%.1fs)", time.time() - t0)
    return result


@web_app.post("/ground")
async def ground(payload: Dict) -> Dict:
    log.info("POST /ground — traced_tokens=%d", len(payload.get("traced_tokens", [])))
    t0 = time.time()
    result = await AlignmentService().align_and_score.remote.aio(payload)  # type: ignore[return-value]
    log.info("POST /ground done (%.1fs)", time.time() - t0)
    return result


@web_app.get("/health")
def health() -> Dict:
    return {"status": "ok", "deploy_tag": DEPLOY_TAG}


@app.function(image=cpu_image, timeout=60 * 35, min_containers=0)
@modal.asgi_app()
def api():
    return web_app
