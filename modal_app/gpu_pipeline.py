"""Modal app: GPU generate+trace and CPU align+score endpoints."""

from __future__ import annotations

from pathlib import Path
import json
from typing import Dict, List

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
    # Modal's current API expects a string like "T4", "A10", "A100-80GB", etc.
    # Keep the config values stable and map "A10G" -> "A10" where needed.
    gpu_type = str(GPU_TYPE).upper()
    if gpu_type == "A10G":
        return "A10"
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
        # Local dev machines may not have circuit-tracer installed.
        # Import here so modal deploy doesn't require it locally.
        from circuit_tracer import ReplacementModel, attribute  # type: ignore

        kg_data = json.loads(Path(KG_PATH).read_text(encoding="utf-8"))
        self._kg_labels = [n.get("label", "") for n in kg_data.get("nodes", []) if n.get("label")]

        self._tracer = ReplacementModel.from_pretrained(
            MODEL_ID,
            TRANSCODER_SET,
            backend=BACKEND,
            device=self.device,
            dtype=self.dtype,
            lazy_encoder=True,
            lazy_decoder=True,
        )
        # Ensure all model parameters and buffers are in the expected dtype.
        self._tracer = self._tracer.to(self.device)
        self._tracer = self._tracer.to(self.dtype)
        # Keep TransformerLens config in sync to prevent dtype mismatches in attention.
        if hasattr(self._tracer, "cfg"):
            self._tracer.cfg.dtype = self.dtype
            self._tracer.cfg.device = self.device
        # Avoid extra buffer casts to reduce GPU memory spikes.
        self._tracer.eval()
        self._attribute = attribute

        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        if BACKEND != "transformerlens":
            from transformers import AutoModelForCausalLM

            self._generator = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                dtype=self.dtype,
                device_map="cuda",
            )

    def _generate(self, prompt: str) -> str:
        if BACKEND == "transformerlens":
            assert self._tracer is not None
            generated = self._tracer.generate(
                prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                return_type="str",
            )
            if isinstance(generated, str) and generated.startswith(prompt):
                return generated[len(prompt) :].strip()
            return generated.strip() if isinstance(generated, str) else str(generated)

        assert self._tokenizer is not None
        assert self._generator is not None
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self._generator.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
        decoded = self._tokenizer.decode(output[0], skip_special_tokens=True)
        if decoded.startswith(prompt):
            return decoded[len(prompt) :].strip()
        return decoded.strip()

    def _find_anchor_terms(self, text: str, limit: int = 4) -> List[str]:
        text_l = text.lower()
        hits = [label for label in self._kg_labels if label.lower() in text_l]
        if self._tokenizer is None:
            return hits[:limit]
        single_token_hits: List[str] = []
        for label in hits:
            token_ids = self._tokenizer.encode(label, add_special_tokens=False)
            if len(token_ids) == 1:
                single_token_hits.append(label)
            if len(single_token_hits) >= limit:
                break
        return single_token_hits

    def _log_cuda(self, stage: str) -> None:
        if not torch.cuda.is_available():
            return
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(
            f"[cuda:{stage}] allocated={allocated:.1f}MiB reserved={reserved:.1f}MiB max={max_alloc:.1f}MiB"
        )

    def _extract_features(self, graph, top_k: int) -> List[Dict]:
        active = graph.active_features[graph.selected_features]
        activations = graph.activation_values
        if activations.numel() == 0 or active.numel() == 0:
            return []
        # Ensure we don't index beyond the available active features.
        k = min(top_k, activations.numel(), active.shape[0])
        vals, idxs = torch.topk(activations, k=k)
        features: List[Dict] = []
        for rank, idx in enumerate(idxs.tolist()):
            layer, pos, feat_idx = active[idx].tolist()
            features.append(
                {
                    "feature_id": f"{MODEL_SHORT_NAME}:{layer}:{feat_idx}",
                    "model": MODEL_SHORT_NAME,
                    "layer": int(layer),
                    "index": int(feat_idx),
                    "label": f"Feature L{layer} #{feat_idx}",
                    "activation": float(vals[rank].item()),
                    "position": int(pos),
                    "top_examples": [],
                }
            )
        return features

    @modal.method()
    def generate_and_trace(self, prompt: str, top_k: int = 12) -> Dict:
        assert self._tracer is not None
        assert self._attribute is not None
        response = self._generate(prompt)
        full_text = f"{prompt}\n{response}".strip()
        anchors = self._find_anchor_terms(full_text)
        traced_tokens: List[Dict] = []

        if not anchors:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            self._log_cuda("before_attribute")
            graph = self._attribute(
                prompt=full_text,
                model=self._tracer,
                batch_size=ATTR_BATCH_SIZE,
                max_n_logits=1,
                max_feature_nodes=MAX_FEATURE_NODES,
                offload=ATTR_OFFLOAD,
            )
            self._log_cuda("after_attribute")
            traced_tokens.append(
                {
                    "token": None,
                    "position": None,
                    "features": self._extract_features(graph, top_k),
                }
            )
        else:
            for term in anchors:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                self._log_cuda("before_attribute")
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
                traced_tokens.append(
                    {
                        "token": term,
                        "position": None,
                        "features": self._extract_features(graph, top_k),
                    }
                )

        return {
            "prompt": prompt,
            "response_text": response,
            "model_used": MODEL_SHORT_NAME,
            "traced_tokens": traced_tokens,
        }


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

        if self.kg is None:
            self.kg = DomainKG(KG_PATH)
            self.kg.ensure_embeddings()

        prompt = payload.get("prompt", "")
        response_text = payload.get("response_text", "")
        traced_tokens = payload.get("traced_tokens", [])
        threshold = float(payload.get("threshold", 0.45))

        kg_labels = [n.label for n in self.kg.all_nodes()]
        segments = segment_response(response_text, kg_labels)

        segment_results = []
        for seg in segments:
            features = []
            for traced in traced_tokens:
                token = (traced.get("token") or "").lower()
                if not token:
                    features.extend(traced.get("features", []))
                    continue
                if token in seg.text.lower():
                    features.extend(traced.get("features", []))

            alignments, _ = align_features(features, self.kg, threshold=threshold)
            grounding = compute_grounding(alignments, self.kg.graph)

            interpretation = _interpret_segment(seg.label, grounding["score"], grounding["alignment_rate"])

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

        return {
            "prompt": prompt,
            "response_text": response_text,
            "segments": segment_results,
            "aggregate_grounding": aggregate,
            "model_used": payload.get("model_used", MODEL_SHORT_NAME),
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
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@web_app.post("/generate")
def generate(payload: Dict) -> Dict:
    prompt = payload.get("prompt", "")
    top_k = int(payload.get("top_k", 12))
    return TracingService().generate_and_trace.remote(prompt, top_k)  # type: ignore[return-value]


@web_app.post("/ground")
def ground(payload: Dict) -> Dict:
    return AlignmentService().align_and_score.remote(payload)  # type: ignore[return-value]


@web_app.get("/health")
def health() -> Dict:
    return {"status": "ok"}


@app.function(image=cpu_image)
@modal.asgi_app()
def api():
    return web_app
