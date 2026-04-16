from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

import httpx

from models.schemas import SAEFeature

logger = logging.getLogger(__name__)


class FeatureService:
    def __init__(self, mock_path: Path) -> None:
        self.mock_path = mock_path
        self._mock_cache = None

    def _load_mock(self) -> dict:
        if self._mock_cache is None:
            self._mock_cache = json.loads(self.mock_path.read_text(encoding='utf-8-sig'))
        return self._mock_cache

    def get_features(self, prompt: str, model: str, top_k: int) -> List[SAEFeature]:
        if model == 'mock':
            return self._mock_features(prompt, top_k)
        return self._neuronpedia_features(prompt, model, top_k)

    def _mock_features(self, prompt: str, top_k: int) -> List[SAEFeature]:
        data = self._load_mock()
        items = data.get('sepsis_query', [])
        features = [SAEFeature(**item) for item in items]
        return features[:top_k]

    def _neuronpedia_features(self, prompt: str, model: str, top_k: int) -> List[SAEFeature]:
        try:
            url = 'https://www.neuronpedia.org/api/search-all'
            resp = httpx.get(url, params={'query': prompt, 'modelId': model}, timeout=10.0)
            resp.raise_for_status()
            payload = resp.json()
            features = _parse_neuronpedia(payload, model)
            if features:
                return features[:top_k]
            logger.warning('Neuronpedia returned no usable features. Falling back to mock.')
        except Exception as exc:
            logger.warning('Neuronpedia call failed: %s. Falling back to mock.', exc)
        return self._mock_features(prompt, top_k)


def _parse_neuronpedia(payload: dict, model: str) -> List[SAEFeature]:
    features: List[SAEFeature] = []
    for item in payload.get('features', []):
        try:
            features.append(
                SAEFeature(
                    feature_id=item.get('feature_id') or f"{model}:{item.get('layer')}:{item.get('index')}",
                    model=item.get('model', model),
                    layer=int(item.get('layer', 0)),
                    index=int(item.get('index', 0)),
                    label=item.get('label', 'Unknown feature'),
                    activation=float(item.get('activation', item.get('activation_score', 0.0))),
                )
            )
        except Exception:
            continue
    return features
