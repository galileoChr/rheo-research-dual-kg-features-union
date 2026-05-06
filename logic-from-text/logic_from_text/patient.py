"""Patient-vignette input layer for prediction-oriented grounding."""

from __future__ import annotations

import re
from typing import Any

from .frames import normalize_anchor
from .query import rank_chains_for_query


CONDITION_TERMS = {
    "atrial fibrillation": ["atrial fibrillation", " af "],
    "hypertension": ["hypertension", "high blood pressure"],
    "prior stroke": ["prior stroke", "previous stroke", "history of stroke", "stroke"],
    "diabetes": ["diabetes", "type 2 diabetes", "t2dm"],
    "heart failure": ["heart failure", "hfpef", "hfref"],
}

CONTRAINDICATION_TERMS = {
    "active bleeding": ["active bleeding", "current bleeding", "major bleeding", "bleeding"],
    "severe renal impairment": ["severe renal impairment", "severe kidney disease", "renal failure"],
}

NEGATION_CUES = ("no", "denies", "denied", "without", "negative for", "not")


def sentence_windows(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def has_negation(sentence: str, term: str) -> bool:
    lowered = f" {sentence.lower()} "
    normalized_term = term.lower().strip()
    for cue in NEGATION_CUES:
        if re.search(rf"\b{re.escape(cue)}\b.{{0,50}}\b{re.escape(normalized_term)}\b", lowered):
            return True
    return False


def term_present(sentence: str, term: str) -> bool:
    lowered = f" {sentence.lower()} "
    term = term.lower()
    if term.strip() == "af":
        return bool(re.search(r"\baf\b", lowered))
    return term in lowered


def add_fact(facts: list[dict[str, Any]], kind: str, value: str, evidence: str, polarity: str = "present", source: str = "rule") -> None:
    normalized = normalize_anchor(value)
    key = (kind, normalized, polarity)
    if any((fact["kind"], fact["normalized"], fact["polarity"]) == key for fact in facts):
        return
    facts.append(
        {
            "fact_id": f"pf{len(facts):03d}",
            "kind": kind,
            "value": value,
            "normalized": normalized,
            "polarity": polarity,
            "evidence": evidence,
            "source": source,
        }
    )


def extract_age(text: str) -> int | None:
    patterns = [
        r"\b(\d{1,3})\s*[- ]?year[- ]old\b",
        r"\bage(?:d)?\s*(\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:yo|y/o)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            age = int(match.group(1))
            if 0 < age < 130:
                return age
    return None


def extract_patient_facts(text: str) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    sentences = sentence_windows(text) or [text]

    age = extract_age(text)
    if age is not None:
        add_fact(facts, "demographic", f"age {age}", text, source="age_pattern")
        if age >= 75:
            add_fact(facts, "risk_factor", "age 75 or older", text, source="age_threshold")
        elif age >= 65:
            add_fact(facts, "risk_factor", "age 65 or older", text, source="age_threshold")

    for sentence in sentences:
        padded = f" {sentence} "
        for condition, terms in CONDITION_TERMS.items():
            for term in terms:
                if term_present(padded, term):
                    polarity = "absent" if has_negation(sentence, term) else "present"
                    kind = "risk_factor" if condition in {"hypertension", "prior stroke", "diabetes", "heart failure"} else "condition"
                    add_fact(facts, kind, condition, sentence, polarity=polarity)
                    break
        for contraindication, terms in CONTRAINDICATION_TERMS.items():
            for term in terms:
                if term_present(padded, term):
                    polarity = "absent" if has_negation(sentence, term) else "present"
                    add_fact(facts, "contraindication", contraindication, sentence, polarity=polarity)
                    break

    if re.search(r"\b(?:anticoagulation|anticoagulants?|oacs?|thromboprophylaxis)\b", text.lower()):
        add_fact(facts, "intervention_context", "anticoagulation or thromboprophylaxis", text)

    return facts


def build_patient_graph(facts: list[dict[str, Any]]) -> dict[str, Any]:
    nodes = [{"id": "patient", "label": "patient", "kind": "patient"}]
    edges = []
    for fact in facts:
        nodes.append(
            {
                "id": fact["fact_id"],
                "label": fact["value"],
                "kind": fact["kind"],
                "polarity": fact["polarity"],
                "evidence": fact["evidence"],
            }
        )
        relation = f"has_{fact['kind']}"
        if fact["polarity"] == "absent":
            relation = f"lacks_{fact['kind']}"
        edges.append({"source": "patient", "target": fact["fact_id"], "type": relation})
    return {"nodes": nodes, "edges": edges}


def present_values(facts: list[dict[str, Any]], kind: str | None = None) -> set[str]:
    return {
        fact["normalized"]
        for fact in facts
        if fact["polarity"] == "present" and (kind is None or fact["kind"] == kind)
    }


def absent_values(facts: list[dict[str, Any]], kind: str | None = None) -> set[str]:
    return {
        fact["normalized"]
        for fact in facts
        if fact["polarity"] == "absent" and (kind is None or fact["kind"] == kind)
    }


def infer_prediction_context(facts: list[dict[str, Any]], question: str | None = None) -> dict[str, Any]:
    present = present_values(facts)
    absent_contraindications = absent_values(facts, "contraindication")
    present_contraindications = present_values(facts, "contraindication")
    stroke_risk_factors = sorted(
        present
        & {
            "age 65 or older",
            "age 75 or older",
            "hypertension",
            "prior stroke",
            "diabetes",
            "heart failure",
        }
    )

    if "atrial fibrillation" not in present:
        return {
            "status": "insufficient_patient_context",
            "prediction_target": "unknown",
            "prediction_statement": "No atrial fibrillation fact was found, so AF thromboprophylaxis prediction is not grounded.",
            "variables": {"stroke_risk_factors": stroke_risk_factors},
            "grounding_question": question or "What guideline evidence is relevant to this patient?",
        }

    if present_contraindications:
        status = "needs_contraindication_review"
        statement = "AF is present, but a possible anticoagulation contraindication is also present."
    elif stroke_risk_factors:
        status = "prediction_candidate"
        statement = "AF is present with stroke-risk factors; anticoagulation or thromboprophylaxis consideration should be grounded in guideline evidence."
    else:
        status = "risk_stratification_needed"
        statement = "AF is present, but the vignette does not include enough stroke-risk factors for a stronger prediction context."

    return {
        "status": status,
        "prediction_target": "af_thromboprophylaxis_consideration",
        "prediction_statement": statement,
        "variables": {
            "condition": "atrial fibrillation",
            "stroke_risk_factors": stroke_risk_factors,
            "absent_contraindications": sorted(absent_contraindications),
            "present_contraindications": sorted(present_contraindications),
        },
        "grounding_question": question
        or "What evidence supports thromboprophylaxis, anticoagulation, or risk stratification for atrial fibrillation?",
    }


def explain_patient_prediction(
    patient_text: str,
    frames: list[dict[str, Any]],
    chains: list[dict[str, Any]],
    question: str | None = None,
    top_k_chains: int = 5,
) -> dict[str, Any]:
    facts = extract_patient_facts(patient_text)
    patient_graph = build_patient_graph(facts)
    prediction = infer_prediction_context(facts, question=question)
    grounding_question = prediction["grounding_question"]
    chain_grounding = rank_chains_for_query(grounding_question, frames, chains, top_k_frames=10, top_k_chains=top_k_chains)
    return {
        "patient_text": patient_text,
        "patient_facts": facts,
        "patient_graph": patient_graph,
        "prediction_context": prediction,
        "chain_grounding": chain_grounding,
        "prediction_explanation_contract": build_prediction_contract(prediction, facts, chain_grounding),
    }


def build_prediction_contract(prediction: dict[str, Any], facts: list[dict[str, Any]], chain_grounding: dict[str, Any]) -> dict[str, Any]:
    answer_contract = chain_grounding.get("answer_contract", {})
    if prediction["status"] not in {"prediction_candidate", "risk_stratification_needed", "needs_contraindication_review"}:
        status = "unverified"
    elif answer_contract.get("status") == "grounded_candidate":
        status = "prediction_grounded_candidate"
    else:
        status = "prediction_unverified"
    return {
        "status": status,
        "prediction_target": prediction["prediction_target"],
        "prediction_statement": prediction["prediction_statement"],
        "patient_fact_ids": [fact["fact_id"] for fact in facts],
        "document_answer_contract": answer_contract,
        "instruction": (
            "Draft only a prediction explanation, not an autonomous medical order. "
            "Use patient facts for patient-specific variables and document chains for evidence. "
            "Do not claim a final treatment decision without a guideline chain and contraindication review."
        ),
    }
