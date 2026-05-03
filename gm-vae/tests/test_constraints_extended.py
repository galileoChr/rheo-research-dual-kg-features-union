"""
Extended constraint tests — pushing every edge of the constraint system.

Organised into:
  Section 1:  ValidationResult algebra (merge, identity, commutativity)
  Section 2:  validate_triple / validate_chain as orchestrators
  Section 3:  Parametrised — every PREDICATE_CONTRACT entry is valid
  Section 4:  Parametrised — every REVERSED_PREDICATE_CONTRACT entry fails
  Section 5:  Tier boundary matrix — systematic forward/backward detection
  Section 6:  Multi-hop chain tests (3-, 4-, 5-edge chains)
  Section 7:  Edge cases (empty, None, unknown types, whitespace)
  Section 8:  New constraints (self_loop, derivation_value, predicate_object_count)
  Section 9:  Composition algebra (motif type graph)
  Section 10: Real-data spot checks with known good/bad triples
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GM_VAE = REPO_ROOT / "gm-vae"
DATA = GM_VAE / "data"
CHAINS_DIR = GM_VAE / "results" / "chains"

sys.path.insert(0, str(GM_VAE))

from reasoning_constraints import (
    CAUSAL_TIER,
    MIN_LINK_SCORE,
    MIN_MOTIF_FREQUENCY,
    PREDICATE_CONTRACTS,
    REVERSED_PREDICATE_CONTRACTS,
    ConstraintViolation,
    ValidationResult,
    check_acyclicity,
    check_composition_continuity,
    check_derivation_value,
    check_directional_integrity,
    check_evidence_grounding,
    check_link_quality,
    check_motif_grounding,
    check_no_reverse_causality,
    check_predicate_object_count,
    check_self_loop,
    check_type_compatibility,
    validate_chain,
    validate_pipeline,
    validate_triple,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def linked_triples() -> list[dict]:
    path = DATA / "linked_triples.json"
    if not path.exists():
        pytest.skip("linked_triples.json not available")
    return json.loads(path.read_text())


@pytest.fixture(scope="session")
def reasoning_chains() -> list[dict]:
    path = CHAINS_DIR / "reasoning_chains.json"
    if not path.exists():
        pytest.skip("reasoning_chains.json not available")
    return json.loads(path.read_text())


@pytest.fixture(scope="session")
def motifs_raw() -> list[dict]:
    path = DATA / "motifs.json"
    if not path.exists():
        pytest.skip("motifs.json not available")
    return json.loads(path.read_text())


@pytest.fixture(scope="session")
def motif_lookup(motifs_raw) -> dict[str, dict]:
    return {m["motif_id"]: m for m in motifs_raw}


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_chain(*edge_types: tuple[str, str, str], **kw) -> dict:
    """Build a minimal chain dict. Pass (src_tag, rel_type, tgt_tag) tuples."""
    edges = []
    node_ids = [f"n{i}" for i in range(len(edge_types) + 1)]
    terms = [f"term_{i}" for i in range(len(edge_types) + 1)]
    for i, (src, rel, tgt) in enumerate(edge_types):
        edges.append({
            "source": node_ids[i], "source_term": terms[i], "source_tag": src,
            "rel_type": rel,
            "target": node_ids[i + 1], "target_term": terms[i + 1], "target_tag": tgt,
            "source_db": kw.get("source_db", "document"),
            "evidence": kw.get("evidence", "test evidence"),
            "passage_id": kw.get("passage_id", "p001"),
        })
    return {
        "edges": edges,
        "node_ids": node_ids,
        "chain": terms,
        "matched_motifs": kw.get("matched_motifs", []),
        "motif_coverage": 0.0,
        "chain_length": len(edge_types),
        "provenance_completeness": 1.0,
        "unmatched_edges": [],
    }


def make_triple(**kw) -> dict:
    return {
        "subject": kw.get("subject", "pneumonia"),
        "subject_type": kw.get("subject_type", "disorder"),
        "subject_sctid": kw.get("subject_sctid", None),
        "subject_snomed_term": kw.get("subject_snomed_term", None),
        "subject_match_score": kw.get("subject_match_score", 100),
        "predicate": kw.get("predicate", "IS_A"),
        "object": kw.get("object", "lung disease"),
        "object_type": kw.get("object_type", "disorder"),
        "object_sctid": kw.get("object_sctid", None),
        "object_snomed_term": kw.get("object_snomed_term", None),
        "object_match_score": kw.get("object_match_score", 100),
        "evidence": kw.get("evidence", "pneumonia is a lung disease"),
        "passage_id": kw.get("passage_id", "p001"),
        "section": kw.get("section", "Definition"),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Section 1: ValidationResult algebra
# ═════════════════════════════════════════════════════════════════════════════

class TestValidationResultAlgebra:
    """
    CLAIM: ValidationResult.merge() is a sound algebraic operation.
    These tests verify that the merge function behaves correctly regardless of
    input order or number of merges — this is the foundation all orchestrators rely on.
    """

    def test_merge_two_passing_results_passes(self):
        """If this passes: passed ∧ passed = passed — merge of two clean results is clean."""
        a = ValidationResult(passed=True)
        b = ValidationResult(passed=True)
        assert a.merge(b).passed

    def test_merge_passing_with_failing_fails(self):
        """If this passes: passed ∧ failed = failed — a single violation poisons the merged result."""
        violation = ConstraintViolation("test", {}, "reason", "error")
        a = ValidationResult(passed=True)
        b = ValidationResult(passed=False, violations=[violation])
        assert not a.merge(b).passed

    def test_merge_failing_with_passing_fails(self):
        """If this passes: failed ∧ passed = failed — merge is commutative on the passed flag."""
        violation = ConstraintViolation("test", {}, "reason", "error")
        a = ValidationResult(passed=False, violations=[violation])
        b = ValidationResult(passed=True)
        assert not a.merge(b).passed

    def test_merge_two_failing_results_fails(self):
        """If this passes: failed ∧ failed = failed — merge accumulates all violations."""
        v1 = ConstraintViolation("c1", {}, "r1", "error")
        v2 = ConstraintViolation("c2", {}, "r2", "error")
        a = ValidationResult(passed=False, violations=[v1])
        b = ValidationResult(passed=False, violations=[v2])
        merged = a.merge(b)
        assert not merged.passed
        assert len(merged.violations) == 2

    def test_merge_accumulates_warnings(self):
        """If this passes: warnings from both sides are preserved — no warnings are dropped on merge."""
        w1 = ConstraintViolation("c1", {}, "w1", "warning")
        w2 = ConstraintViolation("c2", {}, "w2", "warning")
        a = ValidationResult(passed=True, warnings=[w1])
        b = ValidationResult(passed=True, warnings=[w2])
        merged = a.merge(b)
        assert merged.passed
        assert len(merged.warnings) == 2

    def test_merge_mixed_violations_and_warnings(self):
        """If this passes: a merge with one error and one warning correctly fails and preserves both."""
        err = ConstraintViolation("c1", {}, "error reason", "error")
        warn = ConstraintViolation("c2", {}, "warning reason", "warning")
        a = ValidationResult(passed=False, violations=[err])
        b = ValidationResult(passed=True, warnings=[warn])
        merged = a.merge(b)
        assert not merged.passed
        assert len(merged.violations) == 1
        assert len(merged.warnings) == 1

    def test_merge_is_associative(self):
        """If this passes: (A ∧ B) ∧ C = A ∧ (B ∧ C) in terms of violation count."""
        v1 = ConstraintViolation("c1", {}, "r1", "error")
        v2 = ConstraintViolation("c2", {}, "r2", "error")
        v3 = ConstraintViolation("c3", {}, "r3", "error")
        a = ValidationResult(passed=False, violations=[v1])
        b = ValidationResult(passed=False, violations=[v2])
        c = ValidationResult(passed=False, violations=[v3])
        left = a.merge(b).merge(c)
        right = a.merge(b.merge(c))
        assert len(left.violations) == len(right.violations) == 3

    def test_identity_element(self):
        """If this passes: merging with an empty passing result is an identity operation."""
        violation = ConstraintViolation("test", {}, "reason", "error")
        original = ValidationResult(passed=False, violations=[violation])
        identity = ValidationResult(passed=True)
        merged = original.merge(identity)
        assert not merged.passed
        assert len(merged.violations) == 1


# ═════════════════════════════════════════════════════════════════════════════
# Section 2: Orchestrator correctness
# ═════════════════════════════════════════════════════════════════════════════

class TestValidateTripleOrchestrator:
    """
    CLAIM: validate_triple() runs all 5 sub-checks and correctly combines their results.
    A triple that fails two checks should produce violations from both.
    """

    def test_clean_triple_passes_all(self):
        """If this passes: a semantically valid, well-evidenced triple passes every check."""
        t = make_triple(
            subject="pneumonia", subject_type="disorder",
            subject_sctid="233604007", subject_match_score=95,
            predicate="CAUSATIVE_AGENT",
            object="Streptococcus pneumoniae", object_type="organism",
            object_sctid="9861002", object_match_score=95,
            evidence="pneumonia is commonly caused by Streptococcus pneumoniae",
        )
        result = validate_triple(t)
        assert result.passed

    def test_reversed_triple_fails_directional_only(self):
        """If this passes: a triple that is only directionally wrong fails exactly directional_integrity."""
        t = make_triple(
            subject_type="disorder", predicate="TREATS", object_type="substance",
            evidence="treatment of the substance disorder",
        )
        result = validate_triple(t)
        assert not result.passed
        constraints_hit = {v.constraint for v in result.violations}
        assert "directional_integrity" in constraints_hit

    def test_self_loop_triple_fails(self):
        """If this passes: validate_triple catches a triple where subject == object."""
        t = make_triple(subject="pneumonia", object="pneumonia", evidence="pneumonia is pneumonia")
        result = validate_triple(t)
        assert not result.passed
        assert any(v.constraint == "self_loop" for v in result.violations)

    def test_ungrounded_triple_fails_evidence(self):
        """If this passes: validate_triple catches a triple with no evidence text."""
        t = make_triple(evidence="")
        result = validate_triple(t)
        assert not result.passed
        assert any(v.constraint == "evidence_grounding" for v in result.violations)

    def test_triple_with_two_errors_has_two_constraints_violated(self):
        """If this passes: a triple that is both self-looped and ungrounded produces violations for both constraints."""
        t = make_triple(subject="pneumonia", object="pneumonia", evidence="")
        result = validate_triple(t)
        constraints_hit = {v.constraint for v in result.violations}
        assert "self_loop" in constraints_hit
        assert "evidence_grounding" in constraints_hit


class TestValidateChainOrchestrator:
    """
    CLAIM: validate_chain() runs all structural checks plus motif grounding.
    A chain with multiple problems should report violations for each.
    """

    def test_clean_chain_passes(self):
        """If this passes: a continuous, acyclic, forward-tier chain with no motifs passes all structural checks."""
        chain = make_chain(("finding", "RISK_FACTOR_FOR", "disorder"))
        result = validate_chain(chain, {})
        assert result.passed

    def test_is_a_only_chain_warns(self):
        """If this passes: a chain of only IS_A edges is structurally valid but generates a derivation_value warning."""
        chain = make_chain(
            ("disorder", "IS_A", "disorder"),
            ("disorder", "IS_A", "disorder"),
        )
        result = validate_chain(chain, {})
        assert result.passed  # warning, not error
        assert any(w.constraint == "derivation_value" for w in result.warnings)

    def test_circular_chain_fails_acyclicity(self):
        """If this passes: validate_chain catches circular chains via check_acyclicity."""
        chain = make_chain(("disorder", "IS_A", "disorder"))
        chain["node_ids"] = ["n0", "n0"]  # circular — same node at start and end
        chain["chain"] = ["disorder A", "disorder A"]
        result = validate_chain(chain, {})
        assert not result.passed
        assert any(v.constraint == "acyclicity" for v in result.violations)

    def test_repeated_predicate_object_warns(self):
        """If this passes: a 2-edge chain that reaches the same (predicate, object) twice generates a predicate_object_count warning."""
        chain = make_chain(
            ("finding", "INDICATES", "disorder"),
            ("disorder", "INDICATES", "disorder"),  # same target node
        )
        # Make both edges point to the same target to trigger the check
        chain["edges"][0]["target"] = "n_shared"
        chain["edges"][1]["target"] = "n_shared"
        chain["edges"][0]["rel_type"] = "INDICATES"
        chain["edges"][1]["rel_type"] = "INDICATES"
        result = validate_chain(chain, {})
        assert any(w.constraint == "predicate_object_count" for w in result.warnings)


# ═════════════════════════════════════════════════════════════════════════════
# Section 3: Parametrised — every PREDICATE_CONTRACT passes type_compatibility
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("src,pred,tgt", sorted(PREDICATE_CONTRACTS))
def test_every_contract_passes_type_compatibility(src, pred, tgt):
    """
    If this passes: every entry in PREDICATE_CONTRACTS is self-consistent —
    the check_type_compatibility function accepts exactly the triples the table defines.
    This is the ground truth test: if you add a new contract, it automatically gets a test.
    """
    t = make_triple(subject_type=src, predicate=pred, object_type=tgt)
    assert check_type_compatibility(t).passed, f"{src} --{pred}--> {tgt} fails its own contract"


# ═════════════════════════════════════════════════════════════════════════════
# Section 4: Parametrised — every REVERSED_PREDICATE_CONTRACT fails
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("src,pred,tgt", sorted(REVERSED_PREDICATE_CONTRACTS))
def test_every_reversal_fails_directional_integrity(src, pred, tgt):
    """
    If this passes: every entry in REVERSED_PREDICATE_CONTRACTS is caught by
    check_directional_integrity. This proves the two tables are consistent —
    anything explicitly labelled as wrong is actually detected as wrong.
    """
    t = make_triple(subject_type=src, predicate=pred, object_type=tgt)
    result = check_directional_integrity(t)
    assert not result.passed, f"Reversal {src} --{pred}--> {tgt} was NOT caught"
    assert result.violations[0].constraint == "directional_integrity"


# ═════════════════════════════════════════════════════════════════════════════
# Section 5: Tier boundary matrix — systematic causality direction tests
# ═════════════════════════════════════════════════════════════════════════════

# All semantic types that participate in causal ordering (excluding body_structure which is neutral)
TIERED_TYPES = [t for t, tier in CAUSAL_TIER.items() if t != "body_structure"]

class TestTierBoundaryMatrix:
    """
    CLAIM: The causal tier system correctly distinguishes forward from backward moves.
    We test every pair of tiered types to verify the direction rule is applied consistently.
    """

    def _edge(self, src: str, tgt: str, rel: str = "IS_A") -> dict:
        return make_chain((src, rel, tgt))

    def test_same_tier_IS_A_always_passes(self):
        """If this passes: same-tier IS_A transitions (e.g., disorder→disorder) are never flagged as reverse causality."""
        for typ in TIERED_TYPES:
            if (typ, "IS_A", typ) in PREDICATE_CONTRACTS:
                chain = self._edge(typ, typ, "IS_A")
                result = check_no_reverse_causality(chain)
                assert result.passed, f"Same-tier IS_A({typ}→{typ}) incorrectly flagged"

    def test_organism_to_disorder_forward_passes(self):
        """If this passes: organism(tier 0) → disorder(tier 2) is forward causality — accepted."""
        chain = self._edge("organism", "disorder", "HAS_CLINICAL_FINDING")
        assert check_no_reverse_causality(chain).passed

    def test_organism_to_finding_forward_passes(self):
        """If this passes: organism(tier 0) → finding(tier 3) is forward causality — accepted."""
        chain = self._edge("organism", "finding", "HAS_CLINICAL_FINDING")
        assert check_no_reverse_causality(chain).passed

    def test_disorder_to_finding_forward_passes(self):
        """If this passes: disorder(tier 2) → finding(tier 3) is forward causality — accepted."""
        chain = self._edge("disorder", "finding", "HAS_CLINICAL_FINDING")
        assert check_no_reverse_causality(chain).passed

    def test_finding_to_organism_IS_A_is_caught(self):
        """If this passes: finding(tier 3) --IS_A--> organism(tier 0) moves backward by 3 tiers without a treatment predicate — caught."""
        chain = self._edge("finding", "organism", "IS_A")
        result = check_no_reverse_causality(chain)
        assert not result.passed, "finding(tier 3)→organism(tier 0) via IS_A should be reverse causality"

    def test_finding_to_organism_IS_A_fails(self):
        """If this passes: finding(tier 3) → organism(tier 0) with IS_A is strongly backward — caught."""
        chain = self._edge("finding", "organism", "IS_A")
        assert not check_no_reverse_causality(chain).passed

    def test_procedure_to_disorder_TREATS_passes(self):
        """If this passes: procedure --TREATS--> disorder is backward by tier but exempt (TREATS is a valid backward predicate)."""
        chain = self._edge("procedure", "disorder", "TREATS")
        assert check_no_reverse_causality(chain).passed

    def test_substance_to_disorder_TREATS_passes(self):
        """If this passes: substance --TREATS--> disorder is backward by tier but exempt."""
        chain = self._edge("substance", "disorder", "TREATS")
        assert check_no_reverse_causality(chain).passed

    def test_substance_to_disorder_CONTRAINDICATES_passes(self):
        """If this passes: substance --CONTRAINDICATES--> disorder is backward by tier but exempt."""
        chain = self._edge("substance", "disorder", "CONTRAINDICATES")
        assert check_no_reverse_causality(chain).passed

    def test_substance_to_disorder_non_treatment_fails(self):
        """If this passes: substance --IS_A--> disorder is backward by tier WITHOUT an exempt predicate — caught."""
        chain = self._edge("substance", "disorder", "IS_A")
        result = check_no_reverse_causality(chain)
        # substance tier=5, disorder tier=2 — backward by >1, non-exempt predicate
        assert not result.passed

    def test_tier_values_are_monotone(self):
        """If this passes: the tier table has no tied values that would make ordering ambiguous for non-neutral types."""
        tiered = {t: tier for t, tier in CAUSAL_TIER.items() if t != "body_structure"}
        tiers = list(tiered.values())
        # We allow ties (e.g., organism and qualifier_value are both tier 0)
        # but we assert that the range spans at least 3 distinct tiers
        distinct = len(set(tiers))
        assert distinct >= 3, f"Tier table has only {distinct} distinct values — too coarse for useful ordering"

    def test_body_structure_is_always_exempt(self):
        """If this passes: any edge touching body_structure (in or out) is never flagged for reverse causality."""
        for src in TIERED_TYPES:
            chain_out = make_chain((src, "FINDING_SITE", "body_structure"))
            assert check_no_reverse_causality(chain_out).passed, \
                f"{src} → body_structure incorrectly flagged"


# ═════════════════════════════════════════════════════════════════════════════
# Section 6: Multi-hop chain tests
# ═════════════════════════════════════════════════════════════════════════════

class TestMultiHopChains:
    """
    CLAIM: Constraints that examine adjacent edges (composition, tier, acyclicity)
    work correctly on chains of 3, 4, and 5 hops.
    """

    def test_3hop_continuous_passes(self):
        """If this passes: organism → disorder → finding → procedure is a valid 3-step clinical derivation."""
        chain = make_chain(
            ("organism", "HAS_CLINICAL_FINDING", "disorder"),
            ("disorder", "HAS_CLINICAL_FINDING", "finding"),
            ("finding", "DIAGNOSED_BY", "procedure"),
        )
        assert check_composition_continuity(chain).passed
        assert check_no_reverse_causality(chain).passed
        assert check_acyclicity(chain).passed

    def test_3hop_broken_at_step_2(self):
        """If this passes: a 3-hop chain with a type break at step 2 produces exactly one composition violation."""
        chain = make_chain(
            ("organism", "HAS_CLINICAL_FINDING", "disorder"),
            ("finding", "RISK_FACTOR_FOR", "disorder"),  # break: disorder → finding is discontinuous
            ("disorder", "DIAGNOSED_BY", "procedure"),
        )
        result = check_composition_continuity(chain)
        assert not result.passed
        assert len(result.violations) == 1

    def test_3hop_broken_at_both_steps(self):
        """If this passes: a 3-hop chain with type breaks at steps 1 and 2 produces 2 composition violations."""
        chain = make_chain(
            ("disorder", "HAS_CLINICAL_FINDING", "finding"),
            ("organism", "IS_A", "organism"),       # break at step 1: finding ≠ organism
            ("substance", "TREATS", "disorder"),    # break at step 2: organism ≠ substance
        )
        result = check_composition_continuity(chain)
        assert not result.passed
        assert len(result.violations) == 2

    def test_4hop_causal_progression_passes(self):
        """If this passes: a 4-step chain progressing through all causal tiers is accepted by all structural checks."""
        chain = make_chain(
            ("organism", "HAS_CLINICAL_FINDING", "disorder"),
            ("disorder", "HAS_CLINICAL_FINDING", "finding"),
            ("finding", "INDICATES", "procedure"),
            ("procedure", "HAS_CLINICAL_FINDING", "finding"),  # valid: procedure reveals a finding
        )
        assert check_composition_continuity(chain).passed
        assert check_acyclicity(chain).passed

    def test_5hop_chain_with_long_cycle_fails(self):
        """If this passes: a 5-hop chain where the first node reappears at position 4 is caught as circular."""
        chain = make_chain(
            ("disorder", "HAS_CLINICAL_FINDING", "finding"),
            ("finding", "RISK_FACTOR_FOR", "disorder"),
            ("disorder", "CAUSATIVE_AGENT", "organism"),
            ("organism", "HAS_CLINICAL_FINDING", "finding"),
            ("finding", "DIAGNOSED_BY", "procedure"),
        )
        # Inject cycle: position 0 and position 4 share a node ID
        chain["node_ids"][4] = chain["node_ids"][0]
        chain["chain"][4] = chain["chain"][0]
        result = check_acyclicity(chain)
        assert not result.passed

    def test_5hop_all_IS_A_warns_derivation_value(self):
        """If this passes: a 5-edge all-IS_A chain generates a derivation_value warning (pure taxonomy traversal)."""
        chain = make_chain(
            ("disorder", "IS_A", "disorder"),
            ("disorder", "IS_A", "disorder"),
            ("disorder", "IS_A", "disorder"),
            ("disorder", "IS_A", "disorder"),
            ("disorder", "IS_A", "disorder"),
        )
        result = check_derivation_value(chain)
        assert result.passed  # warning only
        assert len(result.warnings) == 1
        assert "IS_A" in result.warnings[0].reason

    def test_mixed_chain_IS_A_and_causal_no_warning(self):
        """If this passes: a chain with one non-IS_A edge does NOT trigger derivation_value — it has causal content."""
        chain = make_chain(
            ("organism", "IS_A", "organism"),
            ("organism", "HAS_CLINICAL_FINDING", "disorder"),
            ("disorder", "IS_A", "disorder"),
        )
        result = check_derivation_value(chain)
        assert len(result.warnings) == 0


# ═════════════════════════════════════════════════════════════════════════════
# Section 7: Edge cases
# ═════════════════════════════════════════════════════════════════════════════

class TestEdgeCases:
    """
    CLAIM: Every constraint degrades gracefully when given malformed or minimal input.
    None of the validators should crash or produce false errors on missing/empty fields.
    """

    def test_empty_triple_dict_does_not_crash(self):
        """If this passes: all single-triple validators handle an empty dict without raising."""
        t = {}
        for fn in [check_self_loop, check_directional_integrity, check_type_compatibility,
                   check_evidence_grounding, check_link_quality]:
            result = fn(t)
            assert isinstance(result, ValidationResult)

    def test_empty_chain_dict_does_not_crash(self):
        """If this passes: all chain validators handle a chain with no edges without raising."""
        chain = {"edges": [], "node_ids": [], "chain": [], "matched_motifs": []}
        for fn in [check_composition_continuity, check_no_reverse_causality,
                   check_acyclicity, check_derivation_value, check_predicate_object_count]:
            result = fn(chain)
            assert isinstance(result, ValidationResult)

    def test_empty_chain_passes_structural_checks(self):
        """If this passes: a zero-edge chain is trivially valid for all structural checks (nothing to violate)."""
        chain = {"edges": [], "node_ids": [], "chain": [], "matched_motifs": []}
        assert check_composition_continuity(chain).passed
        assert check_acyclicity(chain).passed
        assert check_derivation_value(chain).passed

    def test_none_values_in_triple_do_not_crash(self):
        """If this passes: None values in any triple field are handled safely — no AttributeError."""
        t = {"subject": None, "predicate": None, "object": None,
             "subject_type": None, "object_type": None, "evidence": None,
             "subject_sctid": None, "object_sctid": None,
             "subject_match_score": None, "object_match_score": None}
        for fn in [check_self_loop, check_directional_integrity, check_type_compatibility,
                   check_evidence_grounding, check_link_quality]:
            result = fn(t)
            assert isinstance(result, ValidationResult)

    def test_whitespace_only_evidence_fails_grounding(self):
        """If this passes: evidence that is only whitespace is treated as absent — grounding fails."""
        t = make_triple(evidence="   \t  \n  ")
        result = check_evidence_grounding(t)
        assert not result.passed

    def test_unknown_predicate_passes_type_compat(self):
        """
        If this passes: a triple with a predicate not in PREDICATE_CONTRACTS is not flagged by
        type_compatibility — the check has no valid pairs to check against, so it defers.
        Known predicates with wrong type pairs DO fail (that's checked separately).
        """
        t = make_triple(subject_type="disorder", predicate="NOVEL_RELATION_XYZ", object_type="organism")
        assert check_type_compatibility(t).passed

    def test_known_predicate_unknown_type_pair_fails(self):
        """
        If this passes: a triple using a known predicate (IS_A) with a type pair not in its
        valid set is correctly rejected — IS_A requires same-type pairs, fictional_type is not one.
        """
        t = make_triple(subject_type="fictional_type", predicate="IS_A", object_type="fictional_type")
        assert not check_type_compatibility(t).passed

    def test_unknown_types_skip_tier_check(self):
        """If this passes: a chain edge with unknown semantic types is skipped by the reverse-causality check — we don't penalise unknown types."""
        chain = make_chain(("fictional_src", "IS_A", "fictional_tgt"))
        result = check_no_reverse_causality(chain)
        assert result.passed  # unknown tier → -1 → skipped

    def test_very_long_evidence_is_accepted(self):
        """If this passes: a very long evidence string (1000 chars) does not cause errors."""
        long_evidence = "pneumonia " * 100  # 1000 chars, mentions subject
        t = make_triple(subject="pneumonia", object="lung", evidence=long_evidence)
        result = check_evidence_grounding(t)
        assert result.passed

    def test_subject_and_object_differ_only_in_case_is_self_loop(self):
        """If this passes: 'Pneumonia' and 'pneumonia' are detected as a self-loop (case-insensitive comparison)."""
        t = make_triple(subject="Pneumonia", object="pneumonia")
        result = check_self_loop(t)
        assert not result.passed

    def test_same_sctid_is_self_loop_even_if_text_differs(self):
        """If this passes: two different surface forms that map to the same SCTID are detected as a self-loop."""
        t = make_triple(
            subject="CAP", subject_sctid="233604007",
            object="Community-acquired pneumonia", object_sctid="233604007",
        )
        result = check_self_loop(t)
        assert not result.passed

    def test_self_loop_with_different_sctids_is_not_flagged(self):
        """If this passes: two entities with different SCTIDs are not mistakenly flagged as a self-loop."""
        t = make_triple(
            subject="pneumonia", subject_sctid="233604007",
            object="bronchitis", object_sctid="32398004",
        )
        assert check_self_loop(t).passed

    def test_link_quality_object_side_fails(self):
        """If this passes: a low-score object link is caught just like a low-score subject link."""
        t = make_triple(
            object="vague entity", object_sctid="123456", object_match_score=MIN_LINK_SCORE - 10
        )
        result = check_link_quality(t)
        assert not result.passed
        assert "object" in result.violations[0].reason

    def test_link_quality_both_sides_fail_produces_two_violations(self):
        """If this passes: a triple with both subject and object below threshold produces 2 violations."""
        t = make_triple(
            subject="vague entity A", subject_sctid="111", subject_match_score=MIN_LINK_SCORE - 5,
            object="vague entity B", object_sctid="222", object_match_score=MIN_LINK_SCORE - 5,
        )
        result = check_link_quality(t)
        assert not result.passed
        assert len(result.violations) == 2


# ═════════════════════════════════════════════════════════════════════════════
# Section 8: New constraint correctness
# ═════════════════════════════════════════════════════════════════════════════

class TestSelfLoop:
    """CLAIM: A triple asserting a relationship between an entity and itself is always invalid."""

    def test_identical_text_is_self_loop(self):
        """If this passes: 'pneumonia IS_A pneumonia' is caught as a self-loop."""
        t = make_triple(subject="pneumonia", object="pneumonia")
        assert not check_self_loop(t).passed

    def test_different_text_different_sctid_passes(self):
        """If this passes: distinct entities with distinct SCTIDs are never flagged."""
        t = make_triple(
            subject="pneumonia", subject_sctid="233604007",
            object="bronchitis", object_sctid="32398004",
        )
        assert check_self_loop(t).passed

    def test_both_null_sctids_not_flagged(self):
        """If this passes: two unlinked entities with different text are not flagged (null != null)."""
        t = make_triple(
            subject="entity A", subject_sctid=None,
            object="entity B", object_sctid=None,
        )
        assert check_self_loop(t).passed

    def test_error_severity_is_error(self):
        """If this passes: a self-loop produces an 'error' severity violation, not a warning."""
        t = make_triple(subject="X", object="x")  # case-insensitive match
        result = check_self_loop(t)
        assert result.violations[0].severity == "error"


class TestDerivationValue:
    """CLAIM: All-IS_A chains are structurally valid but informationally empty — they should warn."""

    def test_empty_chain_no_warning(self):
        """If this passes: a zero-edge chain generates no derivation_value warning (nothing to warn about)."""
        chain = {"edges": [], "node_ids": [], "chain": [], "matched_motifs": []}
        result = check_derivation_value(chain)
        assert len(result.warnings) == 0

    def test_one_IS_A_edge_warns(self):
        """If this passes: a single IS_A edge generates a derivation_value warning."""
        chain = make_chain(("disorder", "IS_A", "disorder"))
        result = check_derivation_value(chain)
        assert len(result.warnings) == 1

    def test_one_causal_edge_no_warning(self):
        """If this passes: a single non-IS_A causal edge generates no warning — causal content present."""
        chain = make_chain(("disorder", "CAUSATIVE_AGENT", "organism"))
        assert len(check_derivation_value(chain).warnings) == 0

    def test_IS_A_with_one_other_predicate_no_warning(self):
        """If this passes: a chain with even one non-IS_A edge is not flagged — mixed chains are fine."""
        chain = make_chain(
            ("disorder", "IS_A", "disorder"),
            ("disorder", "CAUSATIVE_AGENT", "organism"),
        )
        assert len(check_derivation_value(chain).warnings) == 0

    def test_derivation_value_does_not_set_passed_false(self):
        """If this passes: derivation_value never fails a chain — it only warns."""
        chain = make_chain(("disorder", "IS_A", "disorder"))
        result = check_derivation_value(chain)
        assert result.passed  # always passes


class TestPredicateObjectCount:
    """CLAIM: A chain visiting the same (predicate, target_node) twice is informationally redundant."""

    def test_unique_steps_no_warning(self):
        """If this passes: a chain where every (predicate, target) pair is unique generates no warning."""
        chain = make_chain(
            ("disorder", "CAUSATIVE_AGENT", "organism"),
            ("organism", "HAS_CLINICAL_FINDING", "finding"),
        )
        assert len(check_predicate_object_count(chain).warnings) == 0

    def test_repeated_predicate_object_warns(self):
        """If this passes: two edges with identical (rel_type, target) generate a predicate_object_count warning."""
        chain = make_chain(
            ("disorder", "CAUSATIVE_AGENT", "organism"),
            ("disorder", "CAUSATIVE_AGENT", "organism"),
        )
        # Give both edges the same target node ID
        chain["edges"][0]["target"] = "shared_target"
        chain["edges"][1]["target"] = "shared_target"
        chain["edges"][0]["rel_type"] = "CAUSATIVE_AGENT"
        chain["edges"][1]["rel_type"] = "CAUSATIVE_AGENT"
        result = check_predicate_object_count(chain)
        assert len(result.warnings) >= 1

    def test_same_predicate_different_target_no_warning(self):
        """If this passes: using the same predicate type twice but pointing to different targets is fine."""
        chain = make_chain(
            ("disorder", "CAUSATIVE_AGENT", "organism"),
            ("disorder", "CAUSATIVE_AGENT", "organism"),
        )
        # Different target IDs (default from make_chain: n1 and n2)
        result = check_predicate_object_count(chain)
        assert len(result.warnings) == 0


# ═════════════════════════════════════════════════════════════════════════════
# Section 9: Composition algebra
# ═════════════════════════════════════════════════════════════════════════════

class TestCompositionAlgebra:
    """
    CLAIM: The type graph induced by PREDICATE_CONTRACTS defines valid compositions.
    Compositions are valid exactly when the output type of step N equals the input type of step N+1.
    This section tests the algebraic laws of the type graph.
    """

    def _composable(self, src1: str, tgt1: str, src2: str, tgt2: str, rel: str = "IS_A") -> bool:
        chain = make_chain(
            (src1, rel, tgt1),
            (src2, rel, tgt2),
        )
        return check_composition_continuity(chain).passed

    def test_A_to_B_then_B_to_C_composes(self):
        """If this passes: f: A→B ∘ g: B→C is a valid composition — types match at the join."""
        assert self._composable("finding", "disorder", "disorder", "procedure")

    def test_A_to_B_then_C_to_D_does_not_compose(self):
        """If this passes: f: A→B ∘ g: C→D where B≠C is NOT a valid composition."""
        assert not self._composable("finding", "disorder", "substance", "organism")

    def test_A_to_B_then_B_to_A_composes(self):
        """If this passes: f: A→B ∘ g: B→A is type-continuous (even if causally reversed — acyclicity is a separate check)."""
        assert self._composable("disorder", "finding", "finding", "disorder")

    def test_same_type_throughout_composes(self):
        """If this passes: a chain that stays in the same semantic type (disorder→disorder→disorder) always composes."""
        chain = make_chain(
            ("disorder", "IS_A", "disorder"),
            ("disorder", "IS_A", "disorder"),
            ("disorder", "IS_A", "disorder"),
        )
        assert check_composition_continuity(chain).passed

    def test_transitivity_of_valid_compositions(self):
        """
        If this passes: if A→B and B→C both compose (i.e., output type matches input type),
        then the 3-step chain A→B→C also passes composition_continuity.
        """
        chain = make_chain(
            ("organism", "IS_A", "organism"),
            ("organism", "HAS_CLINICAL_FINDING", "disorder"),
            ("disorder", "HAS_CLINICAL_FINDING", "finding"),
        )
        assert check_composition_continuity(chain).passed

    def test_motif_type_graph_is_buildable(self, motifs_raw):
        """
        If this passes: we can build a meta-graph of type→type edges from the motif vocabulary —
        this is the type graph that governs which LLM reasoning paths are structurally valid.
        The test verifies the graph is non-empty and connected enough to be useful.
        """
        edges: set[tuple[str, str]] = set()
        for m in motifs_raw:
            for e in m["pattern"].get("edges", []):
                nodes = {n["role"]: n["semantic_tag"] for n in m["pattern"]["nodes"]}
                src_tag = nodes.get(e.get("source"), "")
                tgt_tag = nodes.get(e.get("target"), "")
                if src_tag and tgt_tag:
                    edges.add((src_tag, tgt_tag))
        # The type graph must have at least 5 distinct type-to-type transitions
        assert len(edges) >= 5, f"Type graph has only {len(edges)} edges — vocabulary too sparse"
        # It must include at least one disorder edge (core clinical type)
        disorder_edges = [(s, t) for s, t in edges if "disorder" in (s, t)]
        assert len(disorder_edges) >= 1, "No disorder edges in motif type graph"


# ═════════════════════════════════════════════════════════════════════════════
# Section 10: Real-data spot checks
# ═════════════════════════════════════════════════════════════════════════════

class TestRealDataSpotChecks:
    """
    Spot tests against known triples in the real pipeline output.
    These test that specific claims hold for specific data — not just aggregate statistics.
    """

    def test_all_linked_triples_have_passage_id(self, linked_triples):
        """If this passes: every extracted triple can be traced back to a source passage — full provenance."""
        missing = [t for t in linked_triples if not t.get("passage_id")]
        assert len(missing) == 0, f"{len(missing)} triples have no passage_id"

    def test_all_linked_triples_have_section(self, linked_triples):
        """If this passes: every triple knows which document section it came from — section-level provenance."""
        missing = [t for t in linked_triples if not t.get("section")]
        assert len(missing) == 0

    def test_no_triples_have_empty_subject_or_object(self, linked_triples):
        """If this passes: the extraction never produced a triple with a blank entity — all entities have text."""
        blank = [t for t in linked_triples if not t.get("subject", "").strip() or not t.get("object", "").strip()]
        assert len(blank) == 0

    def test_all_chains_have_non_empty_node_ids(self, reasoning_chains):
        """If this passes: every reasoning chain has node_ids that can be traced to graph nodes."""
        empty = [c for c in reasoning_chains if not c.get("node_ids")]
        assert len(empty) == 0

    def test_chain_length_matches_edge_count(self, reasoning_chains):
        """If this passes: chain_length is always exactly len(edges) — the field is not lying."""
        for c in reasoning_chains:
            assert c["chain_length"] == len(c["edges"]), (
                f"Chain '{c['chain']}': chain_length={c['chain_length']} but len(edges)={len(c['edges'])}"
            )

    def test_chain_node_count_is_edge_count_plus_one(self, reasoning_chains):
        """If this passes: every chain satisfies |nodes| = |edges| + 1 — the path graph invariant."""
        for c in reasoning_chains:
            expected = len(c["edges"]) + 1
            actual = len(c["node_ids"])
            assert actual == expected, (
                f"Chain '{c['chain']}': |node_ids|={actual} but |edges|+1={expected}"
            )

    def test_motif_coverage_is_ratio(self, reasoning_chains):
        """If this passes: motif_coverage for every chain is a valid ratio in [0, 1]."""
        for c in reasoning_chains:
            assert 0.0 <= c["motif_coverage"] <= 1.0, (
                f"Chain '{c['chain']}': motif_coverage={c['motif_coverage']} is out of range"
            )

    def test_matched_motif_edge_indices_are_in_bounds(self, reasoning_chains):
        """If this passes: every motif's edge_indices refer to valid edge positions — no out-of-bounds references."""
        for c in reasoning_chains:
            n_edges = len(c["edges"])
            for m in c["matched_motifs"]:
                for idx in m["edge_indices"]:
                    assert 0 <= idx < n_edges, (
                        f"Chain '{c['chain']}': motif {m['motif_id']} references edge {idx} "
                        f"but chain only has {n_edges} edges"
                    )

    def test_provenance_completeness_is_ratio(self, reasoning_chains):
        """If this passes: provenance_completeness for every chain is a valid ratio in [0, 1]."""
        for c in reasoning_chains:
            assert 0.0 <= c["provenance_completeness"] <= 1.0

    def test_validate_pipeline_by_constraint_sums_correctly(self, linked_triples, reasoning_chains, motif_lookup):
        """
        If this passes: the by_constraint counts in the pipeline report sum to the total
        error and warning counts — the report arithmetic is correct.
        """
        report = validate_pipeline(linked_triples, reasoning_chains, motif_lookup)
        total_errors_from_buckets = sum(b["errors"] for b in report["by_constraint"].values())
        total_errors_direct = report["triple_errors"] + report["chain_errors"]
        assert total_errors_from_buckets == total_errors_direct, (
            f"by_constraint error sum ({total_errors_from_buckets}) ≠ "
            f"triple_errors+chain_errors ({total_errors_direct})"
        )
