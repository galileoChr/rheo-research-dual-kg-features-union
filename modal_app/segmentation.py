"""Rule-based clinical segmentation for demo use."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List


@dataclass
class Segment:
    id: int
    text: str
    label: str
    anchor_tokens: List[str]


DIAGNOSIS_KW = {"diagnosis", "consistent", "suggests", "sepsis", "condition", "presentation"}
TREATMENT_KW = {"recommend", "administer", "initiate", "start", "dose", "iv", "antibiotic", "meropenem", "vancomycin"}
MONITOR_KW = {"monitor", "follow", "watch", "check", "assess", "reassess"}
RESIST_KW = {"mrsa", "resistance", "sensitivity", "susceptibility", "coverage"}
WORKUP_KW = {"culture", "lab", "obtain", "order", "blood", "imaging", "ct", "x-ray", "ultrasound"}


def split_sentences(text: str) -> List[str]:
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if s.strip()]


def classify_sentence(sentence: str) -> str:
    s = sentence.lower()
    if any(k in s for k in TREATMENT_KW):
        return "Treatment"
    if any(k in s for k in MONITOR_KW):
        return "Monitoring"
    if any(k in s for k in RESIST_KW):
        return "Resistance consideration"
    if any(k in s for k in WORKUP_KW):
        return "Workup"
    if any(k in s for k in DIAGNOSIS_KW):
        return "Diagnosis"
    return "Other"


def extract_anchor_tokens(text: str, kg_labels: Iterable[str]) -> List[str]:
    text_l = text.lower()
    anchors: List[str] = []
    for label in kg_labels:
        lbl = label.lower()
        if lbl and lbl in text_l:
            anchors.append(label)
    return anchors


def segment_response(text: str, kg_labels: Iterable[str]) -> List[Segment]:
    sentences = split_sentences(text)
    segments: List[Segment] = []
    current = []
    current_label = None
    seg_id = 0
    for sent in sentences:
        label = classify_sentence(sent)
        if current_label is None:
            current_label = label
            current.append(sent)
            continue
        if label == current_label:
            current.append(sent)
        else:
            seg_text = " ".join(current).strip()
            anchors = extract_anchor_tokens(seg_text, kg_labels)
            segments.append(Segment(seg_id, seg_text, current_label, anchors))
            seg_id += 1
            current = [sent]
            current_label = label

    if current:
        seg_text = " ".join(current).strip()
        anchors = extract_anchor_tokens(seg_text, kg_labels)
        segments.append(Segment(seg_id, seg_text, current_label or "Other", anchors))

    return segments

