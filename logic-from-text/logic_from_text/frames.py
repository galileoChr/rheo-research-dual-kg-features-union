"""Rule-based claim-frame extraction for document logic graphs."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


ROLE_PATTERNS: list[tuple[str, list[str]]] = [
    ("recommendation", [r"\brecommend", r"\bshould\b", r"\badvised\b", r"\bguideline"]),
    ("evidence", [r"\breported\b", r"\bfound\b", r"\bshown\b", r"\bobserved\b", r"\bassociated\b"]),
    ("method", [r"\bsurvey\b", r"\bquestionnaire\b", r"\bwe conducted\b", r"\bdata were collected\b", r"\banalys"]),
    ("result", [r"\brespondents?\b", r"\bpercent\b", r"%", r"\breported\b", r"\bidentified\b"]),
    ("gap", [r"\bdeviation", r"\bundertreatment\b", r"\blimited\b", r"\buncertain", r"\bagainst using\b", r"\bbarrier"]),
    ("definition", [r"\bdefined\b", r"\bis a\b", r"\bare a\b", r"\breferred to\b"]),
    ("background", [r"\bprevalence\b", r"\bburden\b", r"\brisk\b", r"\bassociated with\b"]),
]

ANCHOR_STOPWORDS = {
    "according",
    "addition",
    "analyses",
    "appendix",
    "australia",
    "australian",
    "clinical",
    "data",
    "different",
    "findings",
    "guidelines",
    "however",
    "including",
    "patients",
    "reported",
    "respondents",
    "results",
    "section",
    "study",
    "table",
    "the",
    "these",
    "those",
}

IMPORTANT_TERMS = [
    "atrial fibrillation",
    "af",
    "stroke",
    "bleeding",
    "oral anticoagulants",
    "oacs",
    "thromboprophylaxis",
    "clinical guidelines",
    "risk stratification tools",
    "stroke risk assessment tools",
    "bleeding risk assessment tools",
    "cha 2 ds 2 vasc",
    "general practitioners",
    "gps",
    "decision making",
    "undertreatment",
    "recommendations",
]


@dataclass
class Frame:
    frame_id: str
    passage_id: str
    section: str
    sentence_index: int
    text: str
    role: str
    anchors: list[str]
    numbers: list[str]


def clean_text(text: str) -> str:
    text = re.sub(r"==\s*([^=]+)\s*==", r"\1. ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    text = clean_text(text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [part.strip(" ;") for part in parts if len(part.strip()) > 35]


def infer_role(sentence: str) -> str:
    lowered = sentence.lower()
    scores: dict[str, int] = {}
    for role, patterns in ROLE_PATTERNS:
        scores[role] = sum(1 for pattern in patterns if re.search(pattern, lowered))
    if not scores or max(scores.values()) == 0:
        return "statement"
    return max(scores.items(), key=lambda item: (item[1], -len(item[0])))[0]


def normalize_anchor(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return re.sub(r"\s+", " ", text)


def extract_numbers(sentence: str) -> list[str]:
    return re.findall(r"\b\d+(?:\.\d+)?\s*(?:%|/ ?\d+)?\b", sentence)


def extract_anchors(sentence: str) -> list[str]:
    lowered = normalize_anchor(sentence)
    anchors = set()
    for term in IMPORTANT_TERMS:
        if normalize_anchor(term) in lowered:
            anchors.add(normalize_anchor(term))
    for phrase in re.findall(r"\b[A-Z][A-Za-z0-9/()\-]+(?:\s+[A-Z][A-Za-z0-9/()\-]+){0,4}", sentence):
        norm = normalize_anchor(phrase)
        if len(norm) > 2 and norm not in ANCHOR_STOPWORDS:
            anchors.add(norm)
    for phrase in re.findall(r"\b(?:stroke|bleeding|risk|guideline|recommendation|survey|tool|OAC|AF|GP)s?\b", sentence, flags=re.I):
        anchors.add(normalize_anchor(phrase))
    return sorted(anchor for anchor in anchors if anchor and anchor not in ANCHOR_STOPWORDS)


def load_passages(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())


def extract_frames(passages: list[dict]) -> list[Frame]:
    frames: list[Frame] = []
    for passage in passages:
        passage_id = passage.get("passage_id", f"p{len(frames):03d}")
        section = passage.get("section") or "Unknown"
        first_line = passage.get("text", "").split("\n", 1)[0].strip()
        if first_line.startswith("==") and first_line.endswith("=="):
            section = first_line.strip("= ").strip()
        for sentence_index, sentence in enumerate(split_sentences(passage.get("text", ""))):
            frames.append(
                Frame(
                    frame_id=f"f{len(frames):04d}",
                    passage_id=passage_id,
                    section=section,
                    sentence_index=sentence_index,
                    text=sentence,
                    role=infer_role(sentence),
                    anchors=extract_anchors(sentence),
                    numbers=extract_numbers(sentence),
                )
            )
    return frames


def frames_to_json(frames: list[Frame]) -> list[dict]:
    return [asdict(frame) for frame in frames]
