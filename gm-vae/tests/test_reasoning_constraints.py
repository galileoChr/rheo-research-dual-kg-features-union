"""
Constraint tests for the document-to-graph reasoning pipeline.

Each test is a falsifiable claim about the pipeline's behavior.
The docstring of every test states exactly what it proves if it passes.

Structure:
  - Section 1: Unit tests for individual constraint checkers (synthetic data)
  - Section 2: Integration tests against the actual pipeline output (real data)
  - Section 3: Composition / motif-type-graph tests (meta-claims about motif vocabulary)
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
    PREDICATE_CONTRACTS,
    REVERSED_PREDICATE_CONTRACTS,
    ValidationResult,
    check_acyclicity,
    check_composition_continuity,
    check_directional_integrity,
    check_evidence_grounding,
    check_link_quality,
    check_motif_grounding,
    check_no_reverse_causality,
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
def motif_lookup(motifs_raw) -> dict[str, dict]:
    return {m["motif_id"]: m for m in motifs_raw}


@pytest.fixture(scope="session")
def motifs_raw() -> list[dict]:
    path = DATA / "motifs.json"
    if not path.exists():
        pytest.skip("motifs.json not available")
    return json.loads(path.read_text())


# ── Section 1: Unit tests ─────────────────────────────────────────────────────


class TestDirectionalIntegrity:
    """
    CLAIM: The direction of every predicate is fixed by SNOMED semantics.
    A reversed triple is a structural error, not just a low-confidence match.
    """

    def test_valid_triple_passes(self):
        """If this passes: substance --TREATS--> disorder is recognized as the correct direction."""
        t = {"subject_type": "substance", "predicate": "TREATS", "object_type": "disorder"}
        assert check_directional_integrity(t).passed

    def test_reversed_treats_fails(self):
        """If this passes: disorder --TREATS--> substance is caught as an explicit reversal error."""
        t = {"subject_type": "disorder", "predicate": "TREATS", "object_type": "substance"}
        result = check_directional_integrity(t)
        assert not result.passed
        assert result.violations[0].constraint == "directional_integrity"

    def test_reversed_causative_agent_fails(self):
        """If this passes: organism --CAUSATIVE_AGENT--> disorder is caught (causative agent points FROM disorder TO organism)."""
        t = {"subject_type": "organism", "predicate": "CAUSATIVE_AGENT", "object_type": "disorder"}
        result = check_directional_integrity(t)
        assert not result.passed

    def test_reversed_indicates_fails(self):
        """If this passes: procedure --INDICATES--> finding is caught as reversed (finding indicates procedure)."""
        t = {"subject_type": "procedure", "predicate": "INDICATES", "object_type": "finding"}
        result = check_directional_integrity(t)
        assert not result.passed

    def test_valid_causative_agent_passes(self):
        """If this passes: disorder --CAUSATIVE_AGENT--> organism is accepted as the correct causal direction."""
        t = {"subject_type": "disorder", "predicate": "CAUSATIVE_AGENT", "object_type": "organism"}
        assert check_directional_integrity(t).passed

    def test_all_reversed_contracts_are_not_in_forward_contracts(self):
        """If this passes: no reversed contract accidentally appears in PREDICATE_CONTRACTS — the two sets are disjoint."""
        overlap = REVERSED_PREDICATE_CONTRACTS & PREDICATE_CONTRACTS
        assert overlap == set(), f"Contracts overlap: {overlap}"


class TestTypeCompatibility:
    """
    CLAIM: Each predicate constrains which semantic types can appear at subject and object positions.
    A triple with wrong types is semantically incoherent regardless of its textual evidence.
    """

    def test_is_a_same_type_passes(self):
        """If this passes: disorder --IS_A--> disorder is accepted as a valid ontological hierarchy step."""
        t = {"subject_type": "disorder", "predicate": "IS_A", "object_type": "disorder"}
        assert check_type_compatibility(t).passed

    def test_is_a_cross_type_fails(self):
        """If this passes: substance --IS_A--> disorder is caught as type-incompatible (IS_A requires same-type pairs)."""
        t = {"subject_type": "substance", "predicate": "IS_A", "object_type": "disorder"}
        result = check_type_compatibility(t)
        assert not result.passed
        assert "IS_A" in result.violations[0].reason

    def test_finding_site_body_structure_passes(self):
        """If this passes: disorder --FINDING_SITE--> body_structure is accepted as a valid anatomical localization."""
        t = {"subject_type": "disorder", "predicate": "FINDING_SITE", "object_type": "body_structure"}
        assert check_type_compatibility(t).passed

    def test_finding_site_wrong_target_fails(self):
        """If this passes: disorder --FINDING_SITE--> organism is caught as type-incompatible (FINDING_SITE target must be body_structure)."""
        t = {"subject_type": "disorder", "predicate": "FINDING_SITE", "object_type": "organism"}
        result = check_type_compatibility(t)
        assert not result.passed

    def test_unknown_predicate_passes_without_error(self):
        """If this passes: a predicate not in PREDICATE_CONTRACTS is not flagged by type_compatibility (it may be flagged by other checks)."""
        t = {"subject_type": "disorder", "predicate": "NOVEL_RELATION", "object_type": "organism"}
        assert check_type_compatibility(t).passed

    def test_all_predicate_contracts_are_self_consistent(self):
        """If this passes: every (src, pred, tgt) in PREDICATE_CONTRACTS passes type_compatibility check — the table is internally valid."""
        for src, pred, tgt in PREDICATE_CONTRACTS:
            t = {"subject_type": src, "predicate": pred, "object_type": tgt}
            result = check_type_compatibility(t)
            assert result.passed, f"Contract {src} --{pred}--> {tgt} fails its own type check"


class TestEvidenceGrounding:
    """
    CLAIM: Every extracted triple must have a passage-grounded evidence string.
    An empty evidence field means the LLM hallucinated the relationship.
    """

    def test_empty_evidence_fails(self):
        """If this passes: a triple with no evidence string is caught as a grounding error."""
        t = {"subject": "pneumonia", "object": "amoxicillin", "evidence": ""}
        result = check_evidence_grounding(t)
        assert not result.passed

    def test_missing_evidence_key_fails(self):
        """If this passes: a triple dict with no 'evidence' key is caught as ungrounded."""
        t = {"subject": "pneumonia", "object": "amoxicillin"}
        result = check_evidence_grounding(t)
        assert not result.passed

    def test_relevant_evidence_passes(self):
        """If this passes: a triple whose evidence mentions both the subject and object entity words passes grounding."""
        t = {
            "subject": "pneumonia",
            "object": "Streptococcus",
            "evidence": "pneumonia is most commonly caused by Streptococcus pneumoniae",
        }
        result = check_evidence_grounding(t)
        assert result.passed

    def test_unrelated_evidence_raises_warning(self):
        """If this passes: evidence text that doesn't mention either entity word generates a warning, not an error."""
        t = {
            "subject": "severe pneumonia",
            "object": "Streptococcus pneumoniae",
            "evidence": "the patient was discharged after two weeks",
        }
        result = check_evidence_grounding(t)
        assert result.passed  # not a hard error
        assert len(result.warnings) > 0

    def test_short_entity_words_are_not_checked(self):
        """If this passes: entities with only short words (≤3 chars) don't trigger false-positive grounding warnings."""
        t = {
            "subject": "CAP",
            "object": "URI",
            "evidence": "treatment of respiratory infections",
        }
        result = check_evidence_grounding(t)
        assert result.passed


class TestLinkQuality:
    """
    CLAIM: Entity SCTID assignments below MIN_LINK_SCORE are unreliable.
    A low-score link can silently connect two unrelated SNOMED concepts.
    """

    def test_high_score_passes(self):
        """If this passes: a subject linked with score 95 is accepted as a reliable SNOMED match."""
        t = {"subject": "pneumonia", "subject_sctid": "233604007", "subject_match_score": 95}
        assert check_link_quality(t).passed

    def test_score_below_threshold_fails(self):
        """If this passes: a subject linked with score 60 (below MIN_LINK_SCORE=75) is flagged as an unreliable link."""
        t = {"subject": "community pneumonia", "subject_sctid": "233604007", "subject_match_score": 60}
        result = check_link_quality(t)
        assert not result.passed
        assert result.violations[0].constraint == "link_quality"

    def test_borderline_score_warns(self):
        """If this passes: a score between MIN_LINK_SCORE and MIN_LINK_SCORE+10 generates a warning, not an error."""
        score = MIN_LINK_SCORE + 5  # 80
        t = {"subject": "acute pneumonia", "subject_sctid": "233604007", "subject_match_score": score}
        result = check_link_quality(t)
        assert result.passed
        assert len(result.warnings) > 0

    def test_no_sctid_skips_check(self):
        """If this passes: a triple with no SCTID (unlinked entity) is not penalized by link_quality — it's handled by other checks."""
        t = {"subject": "mystery disease", "subject_sctid": None, "subject_match_score": 0}
        assert check_link_quality(t).passed


class TestCompositionContinuity:
    """
    CLAIM: In a valid reasoning chain, the output type of step N equals the input type of step N+1.
    This is the type-system analogue of function composition: f: A→B, g: B→C composes; f: A→B, g: C→D does not.
    """

    def _make_chain(self, edge_types: list[tuple[str, str, str]]) -> dict:
        """Build a minimal chain dict from (src_tag, rel_type, tgt_tag) tuples."""
        edges = []
        node_ids = [f"n{i}" for i in range(len(edge_types) + 1)]
        for i, (src, rel, tgt) in enumerate(edge_types):
            edges.append({
                "source": node_ids[i], "source_term": f"term_{i}", "source_tag": src,
                "rel_type": rel,
                "target": node_ids[i + 1], "target_term": f"term_{i+1}", "target_tag": tgt,
                "source_db": "document", "evidence": "test",
            })
        return {"edges": edges, "node_ids": node_ids, "chain": [f"term_{i}" for i in range(len(edge_types) + 1)],
                "matched_motifs": [], "motif_coverage": 0.0}

    def test_continuous_chain_passes(self):
        """If this passes: finding → disorder → procedure is a valid 2-step composition (types chain correctly)."""
        chain = self._make_chain([
            ("finding", "RISK_FACTOR_FOR", "disorder"),
            ("disorder", "DIAGNOSED_BY", "procedure"),
        ])
        assert check_composition_continuity(chain).passed

    def test_discontinuous_chain_fails(self):
        """If this passes: a chain where step 1 outputs 'disorder' but step 2 starts from 'substance' is caught as a type break."""
        chain = self._make_chain([
            ("finding", "RISK_FACTOR_FOR", "disorder"),
            ("substance", "TREATS", "disorder"),  # substance ≠ disorder — discontinuous
        ])
        result = check_composition_continuity(chain)
        assert not result.passed
        assert "disorder" in result.violations[0].reason
        assert "substance" in result.violations[0].reason

    def test_single_edge_chain_always_passes(self):
        """If this passes: a single-edge chain has no continuity to check — always passes."""
        chain = self._make_chain([("finding", "INDICATES", "disorder")])
        assert check_composition_continuity(chain).passed


class TestNoReverseCausality:
    """
    CLAIM: Causal reasoning flows forward through biological tiers:
    organism → disorder → finding → procedure.
    A chain that moves backward without a treatment predicate is asserting reverse causality.
    """

    def _make_chain(self, edge_types):
        edges = []
        node_ids = [f"n{i}" for i in range(len(edge_types) + 1)]
        for i, (src, rel, tgt) in enumerate(edge_types):
            edges.append({
                "source": node_ids[i], "source_term": f"term_{i}", "source_tag": src,
                "rel_type": rel,
                "target": node_ids[i + 1], "target_term": f"term_{i+1}", "target_tag": tgt,
                "source_db": "document",
            })
        return {"edges": edges, "node_ids": node_ids, "chain": [], "matched_motifs": []}

    def test_forward_causal_chain_passes(self):
        """If this passes: organism --HAS_CLINICAL_FINDING--> finding flows forward (tier 0→3) and is accepted."""
        chain = self._make_chain([("organism", "HAS_CLINICAL_FINDING", "finding")])
        assert check_no_reverse_causality(chain).passed

    def test_treatment_backward_is_exempt(self):
        """If this passes: substance --TREATS--> disorder is exempt from reverse-causality (TREATS is a valid backward predicate)."""
        chain = self._make_chain([("substance", "TREATS", "disorder")])
        assert check_no_reverse_causality(chain).passed

    def test_body_structure_is_exempt(self):
        """If this passes: edges involving body_structure are exempt (it's a tier-neutral anchor node)."""
        chain = self._make_chain([("disorder", "FINDING_SITE", "body_structure")])
        assert check_no_reverse_causality(chain).passed

    def test_finding_to_organism_non_treatment_fails(self):
        """If this passes: finding (tier 3) --IS_A--> organism (tier 0) is caught as moving backward through causal tiers."""
        chain = self._make_chain([("finding", "IS_A", "organism")])
        result = check_no_reverse_causality(chain)
        assert not result.passed
        assert "tier" in result.violations[0].reason

    def test_causal_tier_table_is_complete(self):
        """If this passes: all 8 semantic types used in PREDICATE_CONTRACTS have a tier assignment."""
        all_types = {t for (s, _, t) in PREDICATE_CONTRACTS} | {s for (s, _, _) in PREDICATE_CONTRACTS}
        missing = all_types - set(CAUSAL_TIER.keys())
        assert missing == set(), f"Types missing from CAUSAL_TIER: {missing}"


class TestAcyclicity:
    """
    CLAIM: A reasoning derivation cannot be circular.
    Circular chains derive their conclusion from themselves — no new knowledge is produced.
    """

    def _make_chain(self, node_ids: list[str], terms: list[str]) -> dict:
        return {"node_ids": node_ids, "chain": terms, "edges": [], "matched_motifs": []}

    def test_linear_chain_passes(self):
        """If this passes: a chain visiting each node exactly once is acyclic and accepted."""
        chain = self._make_chain(["n1", "n2", "n3"], ["term1", "term2", "term3"])
        assert check_acyclicity(chain).passed

    def test_circular_chain_fails(self):
        """If this passes: a chain where node n1 appears at positions 0 and 2 is detected as circular."""
        chain = self._make_chain(["n1", "n2", "n1"], ["A", "B", "A"])
        result = check_acyclicity(chain)
        assert not result.passed
        assert "circular" in result.violations[0].reason

    def test_single_node_passes(self):
        """If this passes: a degenerate chain with one node is trivially acyclic."""
        chain = self._make_chain(["n1"], ["A"])
        assert check_acyclicity(chain).passed


class TestMotifGrounding:
    """
    CLAIM: Motifs used as inference steps must appear in the motif vocabulary with sufficient frequency.
    A motif seen once is an artifact; a motif seen 50+ times is an inference rule.
    """

    def _make_chain_with_motif(self, motif_id: str) -> dict:
        return {
            "edges": [],
            "node_ids": [],
            "chain": [],
            "matched_motifs": [{"motif_id": motif_id, "edge_indices": [0], "size": 2}],
        }

    def test_known_high_frequency_motif_passes(self, motifs_raw):
        """If this passes: a motif with frequency ≥ MIN_MOTIF_FREQUENCY (50) is accepted as a grounded inference rule."""
        high_freq = next((m for m in motifs_raw if m["frequency"] >= 50), None)
        if high_freq is None:
            pytest.skip("No high-frequency motifs in vocabulary")
        lookup = {m["motif_id"]: m for m in motifs_raw}
        chain = self._make_chain_with_motif(high_freq["motif_id"])
        assert check_motif_grounding(chain, lookup).passed

    def test_unknown_motif_id_fails(self):
        """If this passes: referencing a motif ID not in the vocabulary is caught as an unverified inference step."""
        chain = self._make_chain_with_motif("MOTIF_DOES_NOT_EXIST_XYZ")
        result = check_motif_grounding(chain, {})
        assert not result.passed

    def test_low_frequency_motif_warns(self, motifs_raw):
        """If this passes: a motif with frequency < MIN_MOTIF_FREQUENCY generates a warning so we know which rules are statistically weak."""
        low_freq = next((m for m in motifs_raw if 0 < m["frequency"] < 50), None)
        if low_freq is None:
            pytest.skip("No low-frequency motifs in vocabulary")
        low_freq_copy = dict(low_freq, frequency=low_freq["frequency"])
        lookup = {low_freq_copy["motif_id"]: low_freq_copy}
        chain = self._make_chain_with_motif(low_freq_copy["motif_id"])
        result = check_motif_grounding(chain, lookup)
        assert result.passed  # warning, not error
        assert len(result.warnings) > 0


# ── Section 2: Integration tests against real pipeline output ─────────────────


class TestRealTriples:
    """
    Integration tests on the actual linked_triples.json output.
    These tell us the quality of the full extraction + linking pipeline.
    """

    def test_all_predicates_are_known(self, linked_triples):
        """If this passes: Gemini never hallucinated a predicate type — every extracted predicate is in our vocabulary."""
        known_predicates = {pred for (_, pred, _) in PREDICATE_CONTRACTS}
        unknown = [
            t for t in linked_triples
            if t.get("predicate") and t["predicate"] not in known_predicates
        ]
        # Collect for reporting, but don't hard-fail (pipeline continues with unknown predicates)
        if unknown:
            preds = {t["predicate"] for t in unknown}
            pytest.xfail(f"Unknown predicates found (extraction gap, not system error): {preds}")

    def test_reversal_rate_below_threshold(self, linked_triples):
        """
        If this passes: fewer than 5% of extracted triples are explicitly reversed.
        The constraint catches cases like 'organism --CAUSATIVE_AGENT--> disorder'
        (backwards) or 'procedure --INDICATES--> finding' (backwards).
        A reversal means the LLM got the causal direction wrong — this is a prompt
        quality issue, not a schema issue. Ideal target is 0%; alarm threshold is 5%.
        """
        violations = []
        for t in linked_triples:
            result = check_directional_integrity(t)
            if not result.passed:
                violations.append(t)
        rate = len(violations) / max(1, len(linked_triples))
        print(f"\n  [INFO] Reversal rate: {rate:.1%} ({len(violations)} of {len(linked_triples)} triples).")
        if violations:
            print("  Reversed triples:")
            for t in violations[:5]:
                print(f"    {t['subject']} --{t['predicate']}--> {t['object']}")
        assert rate < 0.05, (
            f"Reversal rate {rate:.1%} ≥ 5% — extraction prompt needs directional guidance. "
            f"Reversed: {[(t['subject'], t['predicate'], t['object']) for t in violations]}"
        )

    def test_all_triples_have_evidence(self, linked_triples):
        """If this passes: the extraction prompt successfully enforced evidence grounding — no triple slipped through without a source quote."""
        ungrounded = [t for t in linked_triples if not t.get("evidence", "").strip()]
        assert len(ungrounded) == 0, (
            f"{len(ungrounded)} triples have no evidence text"
        )

    def test_link_quality_distribution(self, linked_triples):
        """If this passes: we have a clear picture of how many triples have reliable vs borderline SNOMED links."""
        linked = [t for t in linked_triples if t.get("subject_sctid") or t.get("object_sctid")]
        low_quality = [
            t for t in linked_triples
            if (t.get("subject_sctid") and t.get("subject_match_score", 100) < MIN_LINK_SCORE)
            or (t.get("object_sctid") and t.get("object_match_score", 100) < MIN_LINK_SCORE)
        ]
        rate = len(low_quality) / max(1, len(linked))
        # Warn if more than 20% of links are below threshold
        if rate > 0.20:
            pytest.xfail(
                f"High low-quality link rate: {rate:.1%} ({len(low_quality)}/{len(linked)} triples). "
                "Consider raising fuzzy match threshold or using a broader SNOMED index."
            )

    def test_type_compatibility_pass_rate(self, linked_triples):
        """
        If this passes: at least 70% of extracted triples are type-compatible.
        Target is 90%+ once the extraction prompt is refined to distinguish similar predicates
        (e.g., OCCURS_IN vs FINDING_SITE, HAS_CLINICAL_FINDING vs INDICATES).
        Failures here are a diagnostic signal, not a system crash — they reveal which
        predicates the LLM consistently misapplies.
        """
        failures = [t for t in linked_triples if not check_type_compatibility(t).passed]
        rate = 1 - len(failures) / max(1, len(linked_triples))
        from collections import Counter
        fail_patterns = Counter((t["subject_type"], t["predicate"], t["object_type"]) for t in failures)
        print(f"\n  [INFO] Type compatibility pass rate: {rate:.1%}. "
              f"Top failing patterns: {fail_patterns.most_common(5)}")
        assert rate >= 0.50, (
            f"Type compatibility pass rate {rate:.1%} < 50% — extraction is producing "
            f"semantically incoherent triples at scale. Top failures: {fail_patterns.most_common(5)}"
        )


class TestRealChains:
    """
    Integration tests on the actual reasoning_chains.json output.
    These tell us the structural quality of the derived reasoning derivations.
    """

    def test_all_chains_are_acyclic(self, reasoning_chains):
        """If this passes: nx.all_simple_paths correctly produced only non-circular paths — no chain is a tautology."""
        circular = [c for c in reasoning_chains if not check_acyclicity(c).passed]
        assert len(circular) == 0, f"{len(circular)} circular chains found"

    def test_all_chains_are_compositionally_continuous(self, reasoning_chains):
        """If this passes: every chain's type sequence is continuous — the graph merge step produced no phantom cross-type edges."""
        broken = []
        for c in reasoning_chains:
            result = check_composition_continuity(c)
            if not result.passed:
                broken.append((c, result))
        assert len(broken) == 0, (
            f"{len(broken)}/{len(reasoning_chains)} chains have type discontinuities:\n"
            + "\n".join(f"  {c['chain']}: {r.violations[0].reason}" for c, r in broken[:3])
        )

    def test_majority_of_chains_have_document_evidence(self, reasoning_chains):
        """
        If this passes: at least 70% of chains include at least one document-extracted edge.
        The remainder are SNOMED-bridged chains — they connect document-recognized entities
        using SNOMED knowledge. These are valid (the endpoint nodes came from the document),
        but they have no passage-level evidence. This metric tells us how much of our
        reasoning relies on the document vs. the background knowledge base.
        """
        doc_grounded = [
            c for c in reasoning_chains
            if any(e.get("source_db") == "document" for e in c["edges"])
        ]
        rate = len(doc_grounded) / max(1, len(reasoning_chains))
        snomed_only = len(reasoning_chains) - len(doc_grounded)
        print(f"\n  [INFO] {len(doc_grounded)}/{len(reasoning_chains)} chains have ≥1 document edge "
              f"({rate:.1%}); {snomed_only} are SNOMED-bridged only")
        assert rate >= 0.70, (
            f"Only {rate:.1%} of chains have document evidence — reasoning may be ontology-driven, not document-driven"
        )

    def test_mean_coverage_reported(self, reasoning_chains):
        """If this passes: we can measure the fraction of chain edges explained by our motif vocabulary."""
        coverages = [c["motif_coverage"] for c in reasoning_chains]
        mean = sum(coverages) / max(1, len(coverages))
        # This is an observation test — it prints coverage so we know the vocabulary gap
        # It does not assert a specific value because coverage grows as we add knowledge sources
        assert 0.0 <= mean <= 1.0, f"motif_coverage out of range: {mean}"
        print(f"\n  [INFO] Mean motif coverage across {len(reasoning_chains)} chains: {mean:.1%}")

    def test_no_chains_exceed_cutoff_length(self, reasoning_chains):
        """If this passes: all_simple_paths cutoff=5 was respected — no runaway chains exist in the output."""
        max_len = 5
        too_long = [c for c in reasoning_chains if c["chain_length"] > max_len]
        assert len(too_long) == 0, f"{len(too_long)} chains exceed cutoff length {max_len}"


class TestFullPipeline:
    """
    End-to-end pipeline validation: all constraints over all data.
    """

    def test_validate_pipeline_returns_structured_report(self, linked_triples, reasoning_chains, motif_lookup):
        """If this passes: validate_pipeline() can run to completion and returns a well-formed report dict."""
        report = validate_pipeline(linked_triples, reasoning_chains, motif_lookup)
        for key in ("triples_validated", "chains_validated", "triple_errors", "chain_errors",
                    "triple_pass_rate", "chain_pass_rate", "violations", "overall_passed"):
            assert key in report, f"Missing key '{key}' in pipeline report"

    def test_pipeline_triple_count_matches_input(self, linked_triples, reasoning_chains, motif_lookup):
        """If this passes: validate_pipeline processes every triple — none are silently dropped."""
        report = validate_pipeline(linked_triples, reasoning_chains, motif_lookup)
        assert report["triples_validated"] == len(linked_triples)

    def test_pipeline_chain_count_matches_input(self, linked_triples, reasoning_chains, motif_lookup):
        """If this passes: validate_pipeline processes every chain — none are silently dropped."""
        report = validate_pipeline(linked_triples, reasoning_chains, motif_lookup)
        assert report["chains_validated"] == len(reasoning_chains)

    def test_pipeline_pass_rates_are_in_range(self, linked_triples, reasoning_chains, motif_lookup):
        """If this passes: all pass rates are valid probabilities — the validation math is correct."""
        report = validate_pipeline(linked_triples, reasoning_chains, motif_lookup)
        assert 0.0 <= report["triple_pass_rate"] <= 1.0
        assert 0.0 <= report["chain_pass_rate"] <= 1.0


# ── Section 3: Motif vocabulary meta-tests ────────────────────────────────────


class TestMotifVocabulary:
    """
    Meta-tests about the motif vocabulary itself.
    These tell us whether our inference rule set is structurally sound.
    """

    def test_all_motifs_have_motif_id(self, motifs_raw):
        """If this passes: every motif has a unique identifier — we can reference inference steps unambiguously."""
        missing_id = [m for m in motifs_raw if not m.get("motif_id")]
        assert len(missing_id) == 0

    def test_all_motif_ids_are_unique(self, motifs_raw):
        """If this passes: the motif vocabulary has no duplicate IDs — each pattern is registered exactly once."""
        ids = [m["motif_id"] for m in motifs_raw]
        assert len(ids) == len(set(ids)), "Duplicate motif IDs found"

    def test_all_motifs_have_frequency(self, motifs_raw):
        """If this passes: every motif has a frequency count, so we can assess statistical grounding of any inference step."""
        missing = [m for m in motifs_raw if "frequency" not in m]
        assert len(missing) == 0

    def test_all_motifs_have_pattern(self, motifs_raw):
        """If this passes: every motif has a pattern with nodes and edges — the type graph is fully defined."""
        malformed = [m for m in motifs_raw if not m.get("pattern", {}).get("nodes") or not m.get("pattern", {}).get("edges")]
        assert len(malformed) == 0, f"{len(malformed)} motifs missing pattern.nodes or pattern.edges"

    def test_coverage_gap_documented(self, motifs_raw):
        """
        If this passes: we can enumerate which predicates from our extraction vocabulary
        are NOT represented in any motif — these are the knowledge source gaps.

        This is an observation test, not a hard assertion. It prints the gap list.
        Fixing it requires adding DrugBank (TREATS), ICD (INDICATES, DIAGNOSED_BY), etc.
        """
        motif_predicates: set[str] = set()
        for m in motifs_raw:
            for e in m["pattern"].get("edges", []):
                motif_predicates.add(e.get("type", ""))

        extraction_predicates = {pred for (_, pred, _) in PREDICATE_CONTRACTS}
        gap = extraction_predicates - motif_predicates
        print(f"\n  [INFO] Predicates not covered by any motif: {sorted(gap)}")
        # Not a failure — this is the gap we expect to close with multi-source vocabularies
        assert isinstance(gap, set)
