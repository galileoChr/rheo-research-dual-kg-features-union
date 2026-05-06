"""Map clinician-style questions onto document-logic graphs."""

from __future__ import annotations

import re
from typing import Any

from .frames import extract_anchors, extract_numbers, normalize_anchor
from .graph import anchor_specificity, lexical_overlap


QUERY_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "might",
    "of",
    "or",
    "should",
    "that",
    "the",
    "to",
    "using",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


INTENT_ROLE_HINTS = {
    "why": {"gap", "result", "background"},
    "barrier": {"gap", "result"},
    "recommendation": {"recommendation", "evidence"},
    "should": {"recommendation", "evidence"},
    "evidence": {"evidence", "result"},
    "how": {"method", "result"},
    "method": {"method", "result"},
    "risk": {"background", "evidence", "recommendation"},
}


def infer_query_intents(question: str) -> list[str]:
    lowered = question.lower()
    intents = []
    if re.search(r"\bwhy\b|\bbarriers?\b|\bnot\b|\bagainst\b|\blimited\b", lowered):
        intents.append("why")
    if re.search(r"\bshould\b|\brecommend(?:ed|s|ation)?\b|\btreat(?:ed|ment)?\b|\bconsider\b", lowered):
        intents.append("recommendation")
    if re.search(r"\bevidence\b|\bsupport(?:s|ed)?\b|\bfound\b|\breported\b|\bshown\b", lowered):
        intents.append("evidence")
    if re.search(r"\bhow\b|\bmethod\b|\bsurvey\b|\bmeasured\b|\bquestionnaire\b", lowered):
        intents.append("how")
    if re.search(r"\brisk\b|\bpredict(?:s|ed|ion)?\b|\bprognos", lowered):
        intents.append("risk")
    return intents or ["general"]


def discover_query_anchors(question: str) -> set[str]:
    normalized = normalize_anchor(question)
    tokens = [token for token in normalized.split() if token not in QUERY_STOPWORDS and len(token) > 2]
    anchors = {token for token in tokens if len(token) > 4}
    for n in (2, 3):
        for index in range(0, max(0, len(tokens) - n + 1)):
            phrase = " ".join(tokens[index : index + n])
            if phrase and not all(token in QUERY_STOPWORDS for token in phrase.split()):
                anchors.add(phrase)
    return anchors


def build_query_frame(question: str) -> dict[str, Any]:
    anchors = sorted((set(extract_anchors(question)) | discover_query_anchors(question)) - QUERY_STOPWORDS)
    return {
        "id": "q0000",
        "role": "query",
        "text": question,
        "anchors": anchors,
        "numbers": extract_numbers(question),
        "intents": infer_query_intents(question),
    }


def token_overlap_score(question: str, text: str) -> float:
    return min(1.0, lexical_overlap(question, text) * 3.0)


def anchor_overlap_score(query_anchors: set[str], frame_anchors: set[str]) -> float:
    if not query_anchors or not frame_anchors:
        return 0.0
    shared = query_anchors & frame_anchors
    if not shared:
        return 0.0
    specificity = sum(anchor_specificity(anchor) for anchor in shared)
    return min(1.0, specificity / max(1.0, len(query_anchors) * 0.65))


def role_intent_score(intents: list[str], role: str) -> float:
    hinted_roles = set()
    for intent in intents:
        hinted_roles.update(INTENT_ROLE_HINTS.get(intent, set()))
    if not hinted_roles:
        return 0.0
    return 0.35 if role in hinted_roles else 0.0


def frame_id(frame: dict[str, Any]) -> str:
    return frame.get("frame_id") or frame.get("id") or ""


def score_frame_match(query_frame: dict[str, Any], frame: dict[str, Any]) -> dict[str, Any]:
    query_anchors = set(query_frame.get("anchors", []))
    frame_anchors = set(frame.get("anchors", []))
    anchor_score = anchor_overlap_score(query_anchors, frame_anchors)
    lexical_score = token_overlap_score(query_frame["text"], frame.get("text", ""))
    role_score = role_intent_score(query_frame.get("intents", []), frame.get("role", ""))
    score = round((0.55 * anchor_score) + (0.3 * lexical_score) + role_score, 4)
    return {
        "frame_id": frame_id(frame),
        "role": frame.get("role", "unknown"),
        "section": frame.get("section", "Unknown"),
        "text": frame.get("text", ""),
        "anchors": sorted(frame_anchors),
        "shared_anchors": sorted(query_anchors & frame_anchors),
        "score": score,
        "components": {
            "anchor": round(anchor_score, 4),
            "lexical": round(lexical_score, 4),
            "role_intent": round(role_score, 4),
        },
    }


def match_query_to_frames(question: str, frames: list[dict[str, Any]], top_k: int = 10) -> dict[str, Any]:
    query_frame = build_query_frame(question)
    matches = [score_frame_match(query_frame, frame) for frame in frames]
    matches = [match for match in matches if match["score"] > 0]
    matches.sort(key=lambda match: (-match["score"], match["role"], match["frame_id"]))
    return {"query_frame": query_frame, "matches": matches[:top_k]}


def chain_frame_ids(chain: dict[str, Any]) -> set[str]:
    return {frame_id(frame) for frame in chain.get("frames", []) if frame_id(frame)}


def chain_text(chain: dict[str, Any]) -> str:
    return " ".join(frame.get("text", "") for frame in chain.get("frames", []))


def score_chain_for_query(query_frame: dict[str, Any], matched_frame_ids: set[str], chain: dict[str, Any]) -> dict[str, Any]:
    query_anchors = set(query_frame.get("anchors", []))
    chain_anchors = set(extract_anchors(chain_text(chain)))
    shared_anchors = query_anchors & chain_anchors
    anchor_score = anchor_overlap_score(query_anchors, chain_anchors)
    lexical_score = token_overlap_score(query_frame["text"], chain_text(chain))
    frame_hit_count = len(chain_frame_ids(chain) & matched_frame_ids)
    frame_score = min(1.0, frame_hit_count / 2.0)
    role_score = 0.0
    for role in chain.get("roles", []):
        role_score = max(role_score, role_intent_score(query_frame.get("intents", []), role))
    base_chain_score = min(1.0, float(chain.get("score", 0.0)) / 2.5)
    score = round((0.3 * base_chain_score) + (0.25 * anchor_score) + (0.2 * lexical_score) + (0.2 * frame_score) + role_score, 4)
    return {
        "chain_id": chain.get("chain_id", ""),
        "chain_type": chain.get("chain_type", "document_logic_chain"),
        "score": score,
        "chain_score": chain.get("score", 0.0),
        "length": chain.get("length", 0),
        "roles": chain.get("roles", []),
        "shared_anchors": sorted(shared_anchors),
        "matched_frame_count": frame_hit_count,
        "frames": chain.get("frames", []),
        "edges": chain.get("edges", []),
        "components": {
            "base_chain": round(base_chain_score, 4),
            "anchor": round(anchor_score, 4),
            "lexical": round(lexical_score, 4),
            "matched_frames": round(frame_score, 4),
            "role_intent": round(role_score, 4),
        },
    }


def rank_chains_for_query(
    question: str,
    frames: list[dict[str, Any]],
    chains: list[dict[str, Any]],
    top_k_frames: int = 10,
    top_k_chains: int = 5,
) -> dict[str, Any]:
    frame_result = match_query_to_frames(question, frames, top_k=top_k_frames)
    query_frame = frame_result["query_frame"]
    matched_frame_ids = {match["frame_id"] for match in frame_result["matches"]}
    chain_matches = [score_chain_for_query(query_frame, matched_frame_ids, chain) for chain in chains]
    chain_matches = [match for match in chain_matches if match["score"] > 0]
    chain_matches.sort(key=lambda match: (-match["score"], -match["matched_frame_count"], -match["length"], match["chain_id"]))
    return {
        "question": question,
        "query_frame": query_frame,
        "matched_frames": frame_result["matches"],
        "supporting_chains": chain_matches[:top_k_chains],
        "answer_contract": build_answer_contract(question, query_frame, chain_matches[:top_k_chains]),
    }


def build_answer_contract(question: str, query_frame: dict[str, Any], chains: list[dict[str, Any]]) -> dict[str, Any]:
    if not chains:
        return {
            "status": "unverified",
            "instruction": "No document-logic chain matched the question. Retrieve more sources or answer as unsupported.",
            "allowed_claims": [],
        }
    allowed_claims = []
    for chain in chains:
        allowed_claims.append(
            {
                "chain_id": chain["chain_id"],
                "claim_scope": human_chain_scope(chain),
                "must_cite_frames": [frame_id(frame) for frame in chain["frames"]],
                "bridge_reasons": [edge.get("reason", "") for edge in chain["edges"]],
            }
        )
    return {
        "status": "grounded_candidate",
        "instruction": (
            "Use these chains as the only grounding substrate for a draft answer. "
            "Do not add clinical claims that are not supported by the quoted frames."
        ),
        "query_anchors": query_frame.get("anchors", []),
        "allowed_claims": allowed_claims,
    }


def human_chain_scope(chain: dict[str, Any]) -> str:
    roles = " -> ".join(chain.get("roles", []))
    chain_type = chain.get("chain_type", "document_logic_chain").replace("_", " ")
    return f"{chain_type}: {roles}"
