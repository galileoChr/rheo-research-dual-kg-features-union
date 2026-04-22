"""Feature label resolution from GemmaScope repo or Neuronpedia.

Labels are fetched from Neuronpedia once and cached to:
  /cache/neuronpedia_labels.json   (Modal Volume — survives container restarts)

The in-memory dict is populated from that file on first access and updated on
every new fetch, so a second request for the same feature is always instant.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

# ── Disk cache ──────────────────────────────────────────────────────────────
_CACHE_PATH = Path("/cache/neuronpedia_labels.json")
_mem_cache: Dict[str, Dict] = {}   # key: "{model_id}/{source_id}/{feat_idx}"
_cache_loaded = False


def _ensure_cache_loaded() -> None:
    global _cache_loaded
    if _cache_loaded:
        return
    _cache_loaded = True
    if _CACHE_PATH.exists():
        try:
            _mem_cache.update(json.loads(_CACHE_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass


def _flush_cache() -> None:
    """Write the in-memory cache back to the Modal Volume."""
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(
            json.dumps(_mem_cache, ensure_ascii=False, indent=None),
            encoding="utf-8",
        )
    except Exception:
        pass  # non-fatal: next run will re-fetch any missing labels


def _cache_key(model_id: str, source_id: str, feat_idx: int) -> str:
    return f"{model_id}/{source_id}/{feat_idx}"


# ── HF label map (unchanged) ─────────────────────────────────────────────────
def _extract_label_map(data: Any) -> Dict[str, str]:
    if isinstance(data, dict):
        for key in ("labels", "feature_labels", "feature_metadata", "feature_descriptions"):
            if key in data and isinstance(data[key], dict):
                return _flatten_label_dict(data[key])
        return _flatten_label_dict(data)
    if isinstance(data, list):
        return {str(i): str(v) for i, v in enumerate(data)}
    return {}


def _flatten_label_dict(d: Dict) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            label = v.get("label") or v.get("description") or v.get("title")
            if label:
                out[str(k)] = str(label)
        elif isinstance(v, str):
            out[str(k)] = v
    return out


@lru_cache(maxsize=1)
def load_label_map_from_hf(repo_id: str, candidate_files: tuple[str, ...]) -> Dict[str, str]:
    if not repo_id:
        return {}
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return {}
    for filename in candidate_files:
        try:
            path = hf_hub_download(repo_id=repo_id, filename=filename)
            data = json.loads(open(path, "r", encoding="utf-8").read())
            label_map = _extract_label_map(data)
            if label_map:
                return label_map
        except Exception:
            continue
    return {}


def get_label_from_map(label_map: Dict[str, str], layer: int, feat_idx: int) -> Optional[str]:
    for key in (f"{layer}:{feat_idx}", str(feat_idx), str((layer, feat_idx))):
        if key in label_map:
            return label_map[key]
    return None


# ── Single-feature Neuronpedia fetch ─────────────────────────────────────────
def _fetch_one(model_id: str, source_id: str, feat_idx: int) -> Dict:
    """Fetch label + top_examples for one feature. Returns cached entry if available."""
    _ensure_cache_loaded()
    key = _cache_key(model_id, source_id, feat_idx)
    if key in _mem_cache:
        return _mem_cache[key]

    url = f"https://www.neuronpedia.org/api/feature/{model_id}/{source_id}/{feat_idx}"
    result: Dict = {"label": None, "top_examples": []}

    try:
        import httpx
        resp = httpx.get(url, timeout=12.0)
        if resp.status_code == 200:
            data = resp.json()

            # Label — prefer human/auto explanation over vectorLabel
            label: Optional[str] = None
            for ex in (data.get("explanations") or []):
                if isinstance(ex, dict):
                    txt = ex.get("description") or ex.get("text") or ex.get("label")
                    if txt:
                        label = str(txt).strip()
                        break
            if not label:
                label = (
                    data.get("vectorLabel")
                    or data.get("label")
                    or data.get("description")
                    or data.get("title")
                )
            result["label"] = str(label).strip() if label else None

            # Top activating examples (first 5 activation strings)
            activations = data.get("activations") or []
            result["top_examples"] = [
                str(a.get("tokens_str", "")).strip()
                for a in activations[:5]
                if a.get("tokens_str")
            ]
    except Exception:
        pass

    _mem_cache[key] = result
    return result


# ── Batch enrichment (public API) ─────────────────────────────────────────────
def enrich_features_with_labels(
    features: List[Dict],
    model_id: str,
    source_by_layer: Dict[int, str],
    fallback_source_id: str,
    max_workers: int = 12,
) -> List[Dict]:
    """Populate `label` and `top_examples` for every feature that needs enrichment.

    Features whose label doesn't start with "Feature L" are assumed already labelled
    (e.g. from the circuit-tracer graph metadata) and are skipped.

    Results are written back in-place and the disk cache is flushed once at the end.
    """
    _ensure_cache_loaded()

    # Collect features that need Neuronpedia lookup
    to_fetch: List[tuple[int, int, int, str]] = []  # (list_idx, layer, feat_idx, source_id)
    for i, f in enumerate(features):
        raw_label = f.get("label", "")
        if raw_label and not raw_label.startswith("Feature L"):
            f.setdefault("label_source", "embedded")
            continue  # already has a real label
        layer = f.get("layer")
        feat_idx = f.get("index")
        if layer is None or feat_idx is None:
            continue
        source_id = source_by_layer.get(int(layer), fallback_source_id)
        to_fetch.append((i, int(layer), int(feat_idx), source_id))

    if not to_fetch:
        return features

    # Fetch concurrently
    def _worker(args: tuple) -> tuple[int, Dict]:
        list_idx, layer, feat_idx, source_id = args
        entry = _fetch_one(model_id, source_id, feat_idx)
        return list_idx, entry

    new_fetches = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_worker, args): args for args in to_fetch}
        for future in as_completed(futures):
            try:
                list_idx, entry = future.result()
                f = features[list_idx]
                layer = f.get("layer")
                source_id = source_by_layer.get(int(layer), fallback_source_id) if layer is not None else fallback_source_id
                if entry.get("label"):
                    f["label"] = entry["label"]
                    f["label_source"] = "neuronpedia"
                else:
                    f["label_source"] = "neuronpedia_none"
                f["top_examples"] = entry.get("top_examples") or []
                f["neuronpedia_source_id"] = source_id
                new_fetches += 1
            except Exception:
                pass

    # Only flush to disk if we actually made new requests (avoids unnecessary I/O)
    if new_fetches > 0:
        _flush_cache()

    return features


# ── Legacy single-fetch shim (kept for backward compat) ──────────────────────
def fetch_label_from_neuronpedia(
    model_id: str, source_id: str, feat_idx: int
) -> Optional[str]:
    return _fetch_one(model_id, source_id, feat_idx).get("label")
