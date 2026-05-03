"""
Semantic constraints for compositional reasoning chains.

Every constraint here is a falsifiable claim. If a triple or derivation
violates a constraint, it is flagged — not silently accepted.

Design principle: constraints are data, not code. Adding a new predicate
or semantic type requires only adding a row to the tables below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ── Predicate directional contracts ──────────────────────────────────────────
# Each entry is (source_semantic_tag, predicate, target_semantic_tag).
# A triple is directionally valid if (src_type, pred, tgt_type) is in this set.
# Source: SNOMED relationship model + clinical reasoning conventions.

PREDICATE_CONTRACTS: set[tuple[str, str, str]] = {
    # Ontological hierarchy — same-type only
    ("disorder",                "IS_A",                  "disorder"),
    ("finding",                 "IS_A",                  "finding"),
    ("body_structure",          "IS_A",                  "body_structure"),
    ("organism",                "IS_A",                  "organism"),
    ("substance",               "IS_A",                  "substance"),
    ("procedure",               "IS_A",                  "procedure"),
    ("morphologic_abnormality", "IS_A",                  "morphologic_abnormality"),
    ("qualifier_value",         "IS_A",                  "qualifier_value"),

    # Anatomy
    ("disorder",                "FINDING_SITE",          "body_structure"),
    ("finding",                 "FINDING_SITE",          "body_structure"),
    ("procedure",               "FINDING_SITE",          "body_structure"),

    # Morphology
    ("disorder",                "ASSOCIATED_MORPHOLOGY", "morphologic_abnormality"),
    ("finding",                 "ASSOCIATED_MORPHOLOGY", "morphologic_abnormality"),

    # Etiology
    ("disorder",                "CAUSATIVE_AGENT",       "organism"),
    ("disorder",                "CAUSATIVE_AGENT",       "substance"),
    ("finding",                 "CAUSATIVE_AGENT",       "organism"),

    # Treatment — substance or procedure acts on disorder
    ("substance",               "TREATS",                "disorder"),
    ("procedure",               "TREATS",                "disorder"),
    ("substance",               "CONTRAINDICATES",       "disorder"),
    ("substance",               "CONTRAINDICATES",       "finding"),

    # Clinical presentation
    ("disorder",                "HAS_CLINICAL_FINDING",  "finding"),
    ("organism",                "HAS_CLINICAL_FINDING",  "finding"),

    # Diagnostic indication and method
    ("finding",                 "INDICATES",             "procedure"),
    ("finding",                 "INDICATES",             "disorder"),
    ("disorder",                "INDICATES",             "procedure"),
    ("finding",                 "FINDING_METHOD",        "procedure"),
    ("disorder",                "DIAGNOSED_BY",          "procedure"),
    ("finding",                 "DIAGNOSED_BY",          "procedure"),

    # Risk
    ("finding",                 "RISK_FACTOR_FOR",       "disorder"),
    ("disorder",                "RISK_FACTOR_FOR",       "disorder"),
    ("qualifier_value",         "RISK_FACTOR_FOR",       "disorder"),
    ("substance",               "RISK_FACTOR_FOR",       "disorder"),

    # Attributes
    ("disorder",                "OCCURS_IN",             "qualifier_value"),
    ("finding",                 "OCCURS_IN",             "qualifier_value"),
    ("disorder",                "OCCURS_IN",             "body_structure"),  # "pneumonia occurs in the lung"
    ("disorder",                "SEVERITY",              "qualifier_value"),
    ("finding",                 "SEVERITY",              "qualifier_value"),
    ("procedure",               "METHOD",                "qualifier_value"),
    ("procedure",               "METHOD",                "procedure"),       # "drainage METHOD thoracentesis"

    # Clinical findings from procedures
    ("procedure",               "HAS_CLINICAL_FINDING",  "finding"),         # "X-ray shows consolidation"

    # Pharmacology
    ("substance",               "HAS_ACTIVE_INGREDIENT", "substance"),
}

# Predicates that are explicitly prohibited in the REVERSE direction.
# Entry: (wrong_src, predicate, wrong_tgt) — if a triple matches this, it's a reversal.
REVERSED_PREDICATE_CONTRACTS: set[tuple[str, str, str]] = {
    ("disorder",  "TREATS",          "substance"),
    ("disorder",  "TREATS",          "procedure"),
    ("organism",  "CAUSATIVE_AGENT", "disorder"),
    ("substance", "CAUSATIVE_AGENT", "disorder"),
    ("disorder",  "IS_A",            "finding"),
    ("finding",   "IS_A",            "disorder"),
    ("procedure", "INDICATES",       "finding"),
}

# Causal flow tiers — valid derivations move forward (lower index → higher index)
# or stay at the same tier. Moving backward is reverse causality.
CAUSAL_TIER: dict[str, int] = {
    "organism":                 0,   # causative agents
    "qualifier_value":          0,   # risk modifiers (age, smoking)
    "morphologic_abnormality":  1,   # pathological change
    "disorder":                 2,   # disease state
    "finding":                  3,   # clinical presentation
    "procedure":                4,   # diagnostic / therapeutic act
    "substance":                5,   # treatment (when used as object of TREATS)
    "body_structure":           2,   # anatomical context — neutral
}

# Minimum motif frequency to be trusted as an inference rule
MIN_MOTIF_FREQUENCY = 50

# Minimum entity link score to trust an SCTID
MIN_LINK_SCORE = 75


# ── Result types ──────────────────────────────────────────────────────────────

@dataclass
class ConstraintViolation:
    constraint: str
    triple_or_step: dict
    reason: str
    severity: str  # "error" | "warning"


@dataclass
class ValidationResult:
    passed: bool
    violations: list[ConstraintViolation] = field(default_factory=list)
    warnings: list[ConstraintViolation] = field(default_factory=list)

    def merge(self, other: "ValidationResult") -> "ValidationResult":
        return ValidationResult(
            passed=self.passed and other.passed,
            violations=self.violations + other.violations,
            warnings=self.warnings + other.warnings,
        )


# ── Triple-level validators ───────────────────────────────────────────────────

def check_directional_integrity(triple: dict) -> ValidationResult:
    """
    CLAIM: Every predicate has a fixed semantic direction.
    PROOF: A triple that violates this makes a claim the knowledge source cannot support.
    EXAMPLE violation: disorder --TREATS--> substance (backwards — substance treats disorder)
    """
    src = triple.get("subject_type", "")
    pred = triple.get("predicate", "")
    tgt = triple.get("object_type", "")
    violations = []

    if (src, pred, tgt) in REVERSED_PREDICATE_CONTRACTS:
        violations.append(ConstraintViolation(
            constraint="directional_integrity",
            triple_or_step=triple,
            reason=f"'{src} --{pred}--> {tgt}' is the explicit reverse of the valid direction",
            severity="error",
        ))

    return ValidationResult(passed=len(violations) == 0, violations=violations)


def check_type_compatibility(triple: dict) -> ValidationResult:
    """
    CLAIM: Each predicate is only meaningful between specific semantic type pairs.
    PROOF: 'amoxicillin IS_A pneumonia' is type-incompatible — IS_A requires same-type pairs.
    EXAMPLE violation: substance --IS_A--> disorder
    """
    src = triple.get("subject_type", "")
    pred = triple.get("predicate", "")
    tgt = triple.get("object_type", "")
    violations = []
    warnings = []

    if pred and src and tgt:
        valid_pairs = {(s, t) for (s, p, t) in PREDICATE_CONTRACTS if p == pred}
        if valid_pairs and (src, tgt) not in valid_pairs:
            violations.append(ConstraintViolation(
                constraint="type_compatibility",
                triple_or_step=triple,
                reason=(
                    f"'{src} --{pred}--> {tgt}' is not in the valid type pairs for {pred}. "
                    f"Valid: {sorted(valid_pairs)[:5]}"
                ),
                severity="error",
            ))

    return ValidationResult(passed=len(violations) == 0, violations=violations, warnings=warnings)


def check_evidence_grounding(triple: dict) -> ValidationResult:
    """
    CLAIM: Every extracted triple must have textual evidence from the source passage.
    PROOF: An empty or irrelevant evidence field means the LLM hallucinated the relationship.
    """
    evidence = (triple.get("evidence") or "").strip()
    violations = []
    warnings = []

    if not evidence:
        violations.append(ConstraintViolation(
            constraint="evidence_grounding",
            triple_or_step=triple,
            reason="No evidence text — triple has no source passage support",
            severity="error",
        ))
    else:
        subj = triple.get("subject", "").lower()
        obj = triple.get("object", "").lower()
        ev_lower = evidence.lower()
        subj_words = [w for w in subj.split() if len(w) > 3]
        obj_words = [w for w in obj.split() if len(w) > 3]
        subj_present = any(w in ev_lower for w in subj_words) if subj_words else True
        obj_present = any(w in ev_lower for w in obj_words) if obj_words else True
        if not subj_present or not obj_present:
            warnings.append(ConstraintViolation(
                constraint="evidence_grounding",
                triple_or_step=triple,
                reason=(
                    f"Evidence '{evidence[:80]}' may not mention "
                    f"'{triple.get('subject')}' or '{triple.get('object')}'"
                ),
                severity="warning",
            ))

    return ValidationResult(passed=len(violations) == 0, violations=violations, warnings=warnings)


def check_link_quality(triple: dict, min_score: int = MIN_LINK_SCORE) -> ValidationResult:
    """
    CLAIM: Entity links below min_score are unreliable — the SCTID may be wrong.
    PROOF: A low-score link can make two unrelated SNOMED concepts appear connected.
    """
    violations = []
    warnings = []
    for role in ("subject", "object"):
        score = triple.get(f"{role}_match_score", 100)
        sctid = triple.get(f"{role}_sctid")
        if sctid and score < min_score:
            violations.append(ConstraintViolation(
                constraint="link_quality",
                triple_or_step=triple,
                reason=f"{role} '{triple.get(role)}' linked with score {score} < {min_score}",
                severity="error",
            ))
        elif sctid and score < min_score + 10:
            warnings.append(ConstraintViolation(
                constraint="link_quality",
                triple_or_step=triple,
                reason=f"{role} '{triple.get(role)}' linked with borderline score {score}",
                severity="warning",
            ))
    return ValidationResult(passed=len(violations) == 0, violations=violations, warnings=warnings)


# ── Chain-level validators ────────────────────────────────────────────────────

def check_composition_continuity(chain: dict) -> ValidationResult:
    """
    CLAIM: In a valid reasoning chain, the output type of step N equals the input type of step N+1.
    PROOF: A chain that jumps from 'substance' to 'organism' without a bridge is not continuous reasoning.
    EXAMPLE violation: [finding --TREATS--> substance] then [organism --IS_A--> organism]
                        substance ≠ organism → discontinuous
    """
    edges = chain.get("edges", [])
    violations = []
    for i in range(len(edges) - 1):
        out_type = edges[i].get("target_tag", "")
        in_type = edges[i + 1].get("source_tag", "")
        if out_type and in_type and out_type != in_type:
            violations.append(ConstraintViolation(
                constraint="composition_continuity",
                triple_or_step={"step": i, "edge": edges[i], "next_edge": edges[i + 1]},
                reason=(
                    f"Step {i} outputs type '{out_type}' but step {i+1} expects input type '{in_type}'. "
                    f"Chain breaks: ...{edges[i]['source_term']} → {edges[i]['target_term']} ≠ {edges[i+1]['source_term']}..."
                ),
                severity="error",
            ))
    return ValidationResult(passed=len(violations) == 0, violations=violations)


def check_no_reverse_causality(chain: dict) -> ValidationResult:
    """
    CLAIM: Reasoning flows forward through causal tiers (causative → pathological → presentation → treatment).
    PROOF: A chain moving backwards (treatment → disorder → organism) is asserting that treating
           a disease causes its pathogen to exist — which is false.
    NOTE: body_structure is tier-neutral and exempt from this check.
    """
    edges = chain.get("edges", [])
    violations = []
    for i, edge in enumerate(edges):
        src_tier = CAUSAL_TIER.get(edge.get("source_tag", ""), -1)
        tgt_tier = CAUSAL_TIER.get(edge.get("target_tag", ""), -1)
        if src_tier == -1 or tgt_tier == -1:
            continue
        if edge.get("source_tag") == "body_structure" or edge.get("target_tag") == "body_structure":
            continue
        backward_predicates = {"TREATS", "CONTRAINDICATES", "HAS_ACTIVE_INGREDIENT"}
        if src_tier > tgt_tier + 1 and edge.get("rel_type") not in backward_predicates:
            violations.append(ConstraintViolation(
                constraint="no_reverse_causality",
                triple_or_step={"step": i, "edge": edge},
                reason=(
                    f"Step {i}: '{edge.get('source_tag')}' (tier {src_tier}) → "
                    f"'{edge.get('target_tag')}' (tier {tgt_tier}) moves backwards "
                    f"through causal tiers without a valid treatment predicate"
                ),
                severity="error",
            ))
    return ValidationResult(passed=len(violations) == 0, violations=violations)


def check_acyclicity(chain: dict) -> ValidationResult:
    """
    CLAIM: A valid derivation cannot be circular (A→B→C→A would be a tautology).
    PROOF: If a reasoning chain returns to a node it already visited, the 'conclusion'
           is the same as a premise — no new knowledge is derived.
    """
    node_ids = chain.get("node_ids", [])
    violations = []
    seen: set[str] = set()
    for i, node in enumerate(node_ids):
        if node in seen:
            violations.append(ConstraintViolation(
                constraint="acyclicity",
                triple_or_step={"chain": chain.get("chain", [])},
                reason=f"Node '{chain['chain'][i] if i < len(chain.get('chain',[])) else node}' "
                       f"appears twice — chain is circular",
                severity="error",
            ))
            break
        seen.add(node)
    return ValidationResult(passed=len(violations) == 0, violations=violations)


def check_motif_grounding(chain: dict, motif_lookup: dict[str, dict],
                           min_frequency: int = MIN_MOTIF_FREQUENCY) -> ValidationResult:
    """
    CLAIM: Every motif used as an inference step must be statistically grounded —
           it must appear at least min_frequency times in the source knowledge graph.
    PROOF: A motif that appears only once may be an artifact, not a real pattern.
           Using it as an inference rule is statistically unwarranted.
    """
    violations = []
    warnings = []
    for match in chain.get("matched_motifs", []):
        mid = match.get("motif_id", "")
        motif = motif_lookup.get(mid)
        if motif is None:
            violations.append(ConstraintViolation(
                constraint="motif_grounding",
                triple_or_step=match,
                reason=f"Motif '{mid}' not found in vocabulary — unverified inference step",
                severity="error",
            ))
        elif motif.get("frequency", 0) < min_frequency:
            warnings.append(ConstraintViolation(
                constraint="motif_grounding",
                triple_or_step=match,
                reason=(
                    f"Motif '{mid}' has frequency {motif['frequency']} < {min_frequency} — "
                    f"statistically weak inference step"
                ),
                severity="warning",
            ))
    return ValidationResult(passed=len(violations) == 0, violations=violations, warnings=warnings)


# ── Additional structural validators ─────────────────────────────────────────

def check_self_loop(triple: dict) -> ValidationResult:
    """
    CLAIM: A triple where the subject and object are the same entity is always invalid.
    PROOF: 'pneumonia IS_A pneumonia' is a tautology — no information is added and
           cycles in the type graph become possible.
    NOTE: Checked both by text identity and by SCTID identity (if both are linked).
    """
    subj = (triple.get("subject") or "").strip().lower()
    obj = (triple.get("object") or "").strip().lower()
    subj_id = triple.get("subject_sctid")
    obj_id = triple.get("object_sctid")
    violations = []

    if subj and obj and subj == obj:
        violations.append(ConstraintViolation(
            constraint="self_loop",
            triple_or_step=triple,
            reason=f"Subject and object are identical: '{triple.get('subject')}'",
            severity="error",
        ))
    elif subj_id and obj_id and subj_id == obj_id:
        violations.append(ConstraintViolation(
            constraint="self_loop",
            triple_or_step=triple,
            reason=(
                f"Subject and object map to the same SCTID ({subj_id}): "
                f"'{triple.get('subject')}' and '{triple.get('object')}'"
            ),
            severity="error",
        ))
    return ValidationResult(passed=len(violations) == 0, violations=violations)


def check_derivation_value(chain: dict) -> ValidationResult:
    """
    CLAIM: A chain composed entirely of IS_A edges traverses a taxonomy but derives
           no causal or clinical knowledge.
    PROOF: IS_A(pneumonia, disorder) ∘ IS_A(disorder, disease) tells us where pneumonia
           sits in the ontology — it does not tell us what causes it, how to diagnose it,
           or how to treat it. A reasoning chain is only useful if it crosses at least
           one non-taxonomic edge.
    SEVERITY: warning (the chain is structurally valid but informationally empty).
    """
    edges = chain.get("edges", [])
    warnings = []
    if edges and all(e.get("rel_type") == "IS_A" for e in edges):
        warnings.append(ConstraintViolation(
            constraint="derivation_value",
            triple_or_step=chain,
            reason=(
                f"All {len(edges)} edges are IS_A — this chain traverses a taxonomy "
                f"but derives no causal or clinical knowledge"
            ),
            severity="warning",
        ))
    return ValidationResult(passed=True, warnings=warnings)


def check_predicate_object_count(chain: dict) -> ValidationResult:
    """
    CLAIM: A chain should not repeat the exact same (predicate, object) pair —
           that indicates a merge artefact or a collapsed loop in the graph.
    PROOF: If step 2 and step 4 both assert 'TREATS → amoxicillin', the chain
           has visited the same reasoning step twice, which adds no information.
    """
    edges = chain.get("edges", [])
    seen: set[tuple] = set()
    warnings = []
    for i, e in enumerate(edges):
        key = (e.get("rel_type", ""), e.get("target", ""))
        if key in seen and key != ("", ""):
            warnings.append(ConstraintViolation(
                constraint="predicate_object_count",
                triple_or_step={"step": i, "edge": e},
                reason=f"Step {i}: ({e.get('rel_type')} → {e.get('target_term')}) already appeared earlier in this chain",
                severity="warning",
            ))
        seen.add(key)
    return ValidationResult(passed=True, warnings=warnings)


# ── Full pipeline validators ──────────────────────────────────────────────────

def validate_triple(triple: dict) -> ValidationResult:
    result = ValidationResult(passed=True)
    for check in [check_self_loop, check_directional_integrity, check_type_compatibility,
                  check_evidence_grounding, check_link_quality]:
        result = result.merge(check(triple))
    return result


def validate_chain(chain: dict, motif_lookup: dict[str, dict]) -> ValidationResult:
    result = ValidationResult(passed=True)
    for check in [check_composition_continuity, check_no_reverse_causality,
                  check_acyclicity, check_derivation_value, check_predicate_object_count]:
        result = result.merge(check(chain))
    result = result.merge(check_motif_grounding(chain, motif_lookup))
    return result


def validate_pipeline(
    linked_triples: list[dict],
    chains: list[dict],
    motif_lookup: dict[str, dict],
) -> dict[str, Any]:
    """Run all constraints over the full pipeline output. Returns structured report."""
    triple_results = [validate_triple(t) for t in linked_triples]
    chain_results = [validate_chain(c, motif_lookup) for c in chains]

    triple_errors = sum(len(r.violations) for r in triple_results)
    triple_warnings = sum(len(r.warnings) for r in triple_results)
    chain_errors = sum(len(r.violations) for r in chain_results)
    chain_warnings = sum(len(r.warnings) for r in chain_results)

    all_triple_violations = [v for r in triple_results for v in r.violations]
    all_chain_violations = [v for r in chain_results for v in r.violations]

    constraint_counts: dict[str, dict[str, int]] = {}
    for v in all_triple_violations + all_chain_violations:
        bucket = constraint_counts.setdefault(v.constraint, {"errors": 0, "warnings": 0})
        bucket["errors" if v.severity == "error" else "warnings"] += 1
    for r in triple_results + chain_results:
        for w in r.warnings:
            bucket = constraint_counts.setdefault(w.constraint, {"errors": 0, "warnings": 0})
            bucket["warnings"] += 1

    return {
        "triples_validated": len(linked_triples),
        "chains_validated": len(chains),
        "triple_errors": triple_errors,
        "triple_warnings": triple_warnings,
        "chain_errors": chain_errors,
        "chain_warnings": chain_warnings,
        "overall_passed": triple_errors == 0 and chain_errors == 0,
        "by_constraint": constraint_counts,
        "triple_pass_rate": sum(1 for r in triple_results if r.passed) / max(1, len(triple_results)),
        "chain_pass_rate": sum(1 for r in chain_results if r.passed) / max(1, len(chain_results)),
        "violations": [
            {"level": "triple", "constraint": v.constraint, "reason": v.reason,
             "subject": v.triple_or_step.get("subject", ""), "predicate": v.triple_or_step.get("predicate", ""),
             "object": v.triple_or_step.get("object", "")}
            for v in all_triple_violations
        ] + [
            {"level": "chain", "constraint": v.constraint, "reason": v.reason}
            for v in all_chain_violations
        ],
    }
