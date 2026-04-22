"""Feature label resolution from GemmaScope repo or Neuronpedia."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, Optional


def _extract_label_map(data: Any) -> Dict[str, str]:
    # Support a few common structures:
    # 1) {"labels": { "layer:index": "label", ... }}
    # 2) {"feature_labels": { ... }}
    # 3) { "layer:index": {"label": "..."} }
    # 4) ["label0", "label1", ...]  -> index-based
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
    # Try "layer:index" then index only.
    for key in (f"{layer}:{feat_idx}", str(feat_idx), str((layer, feat_idx))):
        if key in label_map:
            return label_map[key]
    return None


def fetch_label_from_neuronpedia(
    model_id: str, source_id: str, feat_idx: int
) -> Optional[str]:
    if not model_id or not source_id:
        return None
    import json as _json
    import urllib.request as _url

    url = f"https://www.neuronpedia.org/api/feature/{model_id}/{source_id}/{feat_idx}"
    try:
        with _url.urlopen(url, timeout=10) as resp:
            data = _json.loads(resp.read().decode("utf-8"))
        # Best-effort fields
        label = (
            data.get("vectorLabel")
            or data.get("label")
            or data.get("description")
            or data.get("title")
        )
        if label:
            return label
        # Try explanations list (human/auto labels).
        explanations = data.get("explanations")
        if isinstance(explanations, list) and explanations:
            # Prefer the first explanation with text/label.
            for ex in explanations:
                if isinstance(ex, dict):
                    txt = ex.get("text") or ex.get("label") or ex.get("description")
                    if txt:
                        return txt
        return None
    except Exception:
        return None
