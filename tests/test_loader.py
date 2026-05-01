from __future__ import annotations

import importlib.util
from pathlib import Path


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_rf2_snapshot(root: Path) -> Path:
    terminology = root / "Terminology"
    terminology.mkdir(parents=True)
    (terminology / "sct2_Concept_Snapshot_TEST.txt").write_text(
        "id\teffectiveTime\tactive\tmoduleId\tdefinitionStatusId\n"
        "100\t20260101\t1\tm\td\n"
        "200\t20260101\t1\tm\td\n"
        "300\t20260101\t1\tm\td\n"
        "116680003\t20260101\t1\tm\td\n"
        "363698007\t20260101\t1\tm\td\n"
    )
    (terminology / "sct2_Description_Snapshot_TEST.txt").write_text(
        "id\teffectiveTime\tactive\tmoduleId\tconceptId\tlanguageCode\ttypeId\tterm\tcaseSignificanceId\n"
        "d1\t20260101\t1\tm\t100\ten\t900000000000003001\tPneumonia (disorder)\tc\n"
        "d2\t20260101\t1\tm\t200\ten\t900000000000003001\tLung structure (body structure)\tc\n"
        "d3\t20260101\t1\tm\t300\ten\t900000000000003001\tThoracic structure (body structure)\tc\n"
        "d4\t20260101\t1\tm\t116680003\ten\t900000000000003001\tIs a (attribute)\tc\n"
        "d5\t20260101\t1\tm\t363698007\ten\t900000000000003001\tFinding site (attribute)\tc\n"
    )
    (terminology / "sct2_Relationship_Snapshot_TEST.txt").write_text(
        "id\teffectiveTime\tactive\tmoduleId\tsourceId\tdestinationId\trelationshipGroup\ttypeId\tcharacteristicTypeId\tmodifierId\n"
        "r1\t20260101\t1\tm\t100\t200\t0\t363698007\tc\tm\n"
        "r2\t20260101\t1\tm\t200\t300\t0\t116680003\tc\tm\n"
    )
    return root


def test_rf2_loader_returns_concepts_and_relationships(tmp_path: Path) -> None:
    module = load_module("build_snomed_graph", Path("gm-vae/build_snomed_graph.py"))
    rf2_dir = write_rf2_snapshot(tmp_path / "Snapshot")

    loader = module.SnomedRF2Loader(str(rf2_dir))
    concepts = loader.load_concepts()
    relationships = loader.load_relationships()

    assert len(concepts) == 5
    assert len(relationships) == 2
    assert {concept["semantic_tag"] for concept in concepts} >= {"disorder", "body structure"}
    assert {rel["rel_type"] for rel in relationships} == {"FINDING_SITE", "IS_A"}


def test_relationships_reference_loaded_concepts(tmp_path: Path) -> None:
    module = load_module("build_snomed_graph", Path("gm-vae/build_snomed_graph.py"))
    rf2_dir = write_rf2_snapshot(tmp_path / "Snapshot")
    loader = module.SnomedRF2Loader(str(rf2_dir))

    concept_ids = {concept["id"] for concept in loader.load_concepts()}
    for rel in loader.load_relationships():
        assert rel["source_id"] in concept_ids
        assert rel["target_id"] in concept_ids
