from __future__ import annotations

import re
from typing import List

from models.schemas import Segment

DIAGNOSIS = {'sepsis', 'diagnosis', 'consistent with', 'suggests', 'condition', 'presentation'}
TREATMENT = {'recommend', 'administer', 'initiate', 'start', 'dose', 'mg', 'iv', 'antibiotic', 'meropenem', 'vancomycin', 'ceftriaxone', 'piperacillin', 'cefepime'}
MONITORING = {'monitor', 'follow', 'watch for', 'check', 'assess', 'reassess', 'urine output'}
RESISTANCE = {'mrsa', 'resistance', 'sensitivity', 'susceptibility', 'coverage'}
WORKUP = {'culture', 'lab', 'obtain', 'order', 'blood', 'imaging', 'ct', 'x-ray'}

DRUGS = {'meropenem', 'vancomycin', 'piperacillin-tazobactam', 'ceftriaxone', 'cefepime', 'levofloxacin'}


def segment_response(text: str) -> List[Segment]:
    sentences = _split_sentences(text)
    labeled = [(_label_sentence(s), s) for s in sentences if s.strip()]

    segments: List[Segment] = []
    current_label = None
    current_text: list[str] = []
    seg_id = 0

    def flush() -> None:
        nonlocal seg_id
        if current_text:
            combined = ' '.join(current_text).strip()
            segments.append(
                Segment(
                    id=seg_id,
                    text=combined,
                    label=current_label or 'General',
                    anchor_tokens=_extract_anchors(combined),
                    features=[],
                    alignments=[],
                    grounding_score=0.0,
                    grounding_entropy=0.0,
                    kg_path=[],
                    interpretation='',
                )
            )
            seg_id += 1

    for label, sentence in labeled:
        if current_label is None:
            current_label = label
            current_text = [sentence]
            continue
        if label == current_label:
            current_text.append(sentence)
        else:
            flush()
            current_label = label
            current_text = [sentence]

    flush()
    return segments


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def _label_sentence(sentence: str) -> str:
    lower = sentence.lower()
    if _contains_any(lower, DIAGNOSIS):
        return 'Diagnosis'
    if _contains_any(lower, TREATMENT):
        return 'Treatment'
    if _contains_any(lower, MONITORING):
        return 'Monitoring'
    if _contains_any(lower, RESISTANCE):
        return 'Resistance consideration'
    if _contains_any(lower, WORKUP):
        return 'Workup'
    return 'General'


def _contains_any(text: str, terms: set[str]) -> bool:
    return any(term in text for term in terms)


def _extract_anchors(text: str) -> list[str]:
    anchors = set()
    lower = text.lower()
    for drug in DRUGS:
        if drug in lower:
            anchors.add(drug)
    nouns = re.findall(r'\b[a-zA-Z\-]{4,}\b', lower)
    for noun in nouns:
        if noun in anchors:
            continue
        anchors.add(noun)
    return sorted(anchors)
