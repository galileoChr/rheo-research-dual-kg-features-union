from __future__ import annotations

from dataclasses import dataclass
from typing import List

import httpx

from models.schemas import SAEFeature


@dataclass
class NeuronpediaResult:
    features: List[SAEFeature]


class NeuronpediaClient:
    def __init__(self, mock_mode: bool = False) -> None:
        self.mock_mode = mock_mode
        self.base_url = "https://www.neuronpedia.org"

    def search(self, term: str, model: str = "gemma-2-2b") -> NeuronpediaResult:
        if self.mock_mode:
            return NeuronpediaResult(features=_mock_features(term))
        try:
            url = f"{self.base_url}/api/search"
            resp = httpx.get(url, params={"query": term, "model": model}, timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            features = _parse_api_result(data, model)
            if features:
                return NeuronpediaResult(features=features)
        except Exception:
            pass
        # Fallback to mock if API fails or returns no usable data.
        return NeuronpediaResult(features=_mock_features(term))


def _parse_api_result(data: dict, model: str) -> List[SAEFeature]:
    features: List[SAEFeature] = []
    for item in data.get("features", []):
        try:
            features.append(
                SAEFeature(
                    model=item.get("model", model),
                    layer=int(item.get("layer", 0)),
                    index=int(item.get("index", 0)),
                    label=item.get("label", "Unknown feature"),
                    activation_score=float(item.get("activation_score", 0.0)),
                    top_activating_examples=item.get("top_activating_examples", []),
                )
            )
        except Exception:
            continue
    return features


def _mock_features(term: str) -> List[SAEFeature]:
    label_term = term.strip().lower()
    features = [
        SAEFeature(
            model="gemma-3-27b",
            layer=44,
            index=61170,
            label="ICD-10 A41.9 sepsis, unspecified organism",
            activation_score=2442.17,
            top_activating_examples=[
                "A41.9 Sepsis, unspecified organism",
                "Sepsis unspecified organism ICD-10 A41.9",
            ],
        ),
        SAEFeature(
            model="gemma-2-2b",
            layer=30,
            index=11821,
            label="Septic shock with vasopressors and hypotension",
            activation_score=1934.4,
            top_activating_examples=[
                "Septic shock requiring norepinephrine",
                "MAP < 65 despite fluids",
            ],
        ),
        SAEFeature(
            model="gemma-2-2b",
            layer=28,
            index=7422,
            label="Elevated lactate and ICU resuscitation bundle",
            activation_score=1678.9,
            top_activating_examples=[
                "Lactate > 2 mmol/L",
                "ICU sepsis bundle resuscitation",
            ],
        ),
        SAEFeature(
            model="gemma-2-2b",
            layer=24,
            index=5021,
            label="Endotoxic shock and gram-negative bacteremia",
            activation_score=1421.6,
            top_activating_examples=[
                "Endotoxic shock from gram-negative infection",
                "E. coli bacteremia leading to sepsis",
            ],
        ),
        SAEFeature(
            model="gemma-2-2b",
            layer=31,
            index=13444,
            label="Sepsis-associated encephalopathy and altered mental status",
            activation_score=1399.2,
            top_activating_examples=[
                "Sepsis-associated encephalopathy",
                "Delirium during sepsis",
            ],
        ),
        SAEFeature(
            model="gemma-2-2b",
            layer=26,
            index=9055,
            label="Bacterial infection plus inflammatory response overlap",
            activation_score=1214.1,
            top_activating_examples=[
                "Bacterial infection with systemic inflammation",
                "SIRS in bacteremia",
            ],
        ),
        SAEFeature(
            model="qwen3-4b",
            layer=8,
            index=96437,
            label="Polysemantic collision: 'Real Thing' ad copy and septic context",
            activation_score=622.7,
            top_activating_examples=[
                "the Real Thing",
                "Sepsis clinical note with unrelated ad snippet",
            ],
        ),
    ]
    if label_term and label_term not in ("sepsis", "septic shock"):
        features.append(
            SAEFeature(
                model="gemma-2-2b",
                layer=20,
                index=3102,
                label=f"Clinical context mentions {label_term}",
                activation_score=811.3,
                top_activating_examples=[f"{label_term} in ICU note"],
            )
        )
    return features
