from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_frame_extraction_roles_and_anchors() -> None:
    frames_mod = load_module("frames", Path("logic-from-text/logic_from_text/frames.py"))
    passages = [
        {
            "passage_id": "p001",
            "section": "Intro",
            "text": "Clinical guidelines recommend thromboprophylaxis with oral anticoagulants in AF. A survey reported limited use of stroke risk assessment tools.",
        }
    ]

    frames = frames_mod.extract_frames(passages)

    assert len(frames) == 2
    assert {frame.role for frame in frames} >= {"recommendation", "gap"}
    assert any("thromboprophylaxis" in frame.anchors for frame in frames)


def test_logic_graph_finds_chain() -> None:
    frames_mod = load_module("frames", Path("logic-from-text/logic_from_text/frames.py"))
    graph_mod = load_module("logic_graph", Path("logic-from-text/logic_from_text/graph.py"))
    chains_mod = load_module("logic_chains", Path("logic-from-text/logic_from_text/chains.py"))
    passages = [
        {
            "passage_id": "p001",
            "section": "Intro",
            "text": "Atrial fibrillation is associated with increased stroke risk. Clinical guidelines recommend thromboprophylaxis with oral anticoagulants in AF. A survey reported limited use of clinical guidelines by GPs.",
        }
    ]

    frames = frames_mod.frames_to_json(frames_mod.extract_frames(passages))
    graph = graph_mod.build_logic_graph(frames)
    chains = chains_mod.find_logic_chains(graph)

    assert graph["edges"]
    assert chains


def test_anchor_specificity_downweights_generic_topic_links() -> None:
    graph_mod = load_module("logic_graph", Path("logic-from-text/logic_from_text/graph.py"))

    assert graph_mod.anchor_specificity("af") < graph_mod.anchor_specificity("stroke risk assessment tools")
    assert graph_mod.anchor_specificity("clinical guidelines") < graph_mod.anchor_specificity("cha 2 ds 2 vasc")


def test_anchor_extraction_filters_sentence_initial_stopwords() -> None:
    frames_mod = load_module("frames", Path("logic-from-text/logic_from_text/frames.py"))

    anchors = frames_mod.extract_anchors("The stroke risk assessment tools were used to guide decisions.")

    assert "the" not in anchors
    assert "stroke risk assessment tools" in anchors


def test_specific_shared_anchor_beats_generic_shared_anchor() -> None:
    frames_mod = load_module("frames", Path("logic-from-text/logic_from_text/frames.py"))
    graph_mod = load_module("logic_graph", Path("logic-from-text/logic_from_text/graph.py"))
    passages = [
        {
            "passage_id": "p001",
            "section": "Intro",
            "text": "Atrial fibrillation is associated with increased stroke risk. A survey reported limited use of stroke risk assessment tools in AF. The stroke risk assessment tools were used to guide thromboprophylaxis decisions.",
        }
    ]

    frames = frames_mod.frames_to_json(frames_mod.extract_frames(passages))
    graph = graph_mod.build_logic_graph(frames)
    shared = [edge for edge in graph["edges"] if edge["type"] == "shared_anchor"]
    generic = [edge for edge in shared if edge["reason"] == "risk"]
    specific = [edge for edge in shared if edge["reason"] == "stroke risk assessment tools"]

    assert generic
    assert specific
    assert max(edge["weight"] for edge in specific) > max(edge["weight"] for edge in generic)


def test_chain_ranking_prefers_multi_step_role_chain() -> None:
    frames_mod = load_module("frames", Path("logic-from-text/logic_from_text/frames.py"))
    graph_mod = load_module("logic_graph", Path("logic-from-text/logic_from_text/graph.py"))
    chains_mod = load_module("logic_chains", Path("logic-from-text/logic_from_text/chains.py"))
    passages = [
        {
            "passage_id": "p001",
            "section": "Intro",
            "text": "Atrial fibrillation is associated with increased stroke risk. We conducted a survey of GPs about stroke risk assessment tools. Respondents reported limited use of stroke risk assessment tools. This limited use indicates an implementation gap in thromboprophylaxis decision making.",
        }
    ]

    frames = frames_mod.frames_to_json(frames_mod.extract_frames(passages))
    graph = graph_mod.build_logic_graph(frames)
    chains = chains_mod.find_logic_chains(graph, max_depth=4, max_chains=10)

    assert chains
    assert chains[0]["length"] >= 2
    assert chains[0]["score"] >= chains[-1]["score"]
    assert chains[0]["chain_type"] in {"method_result_chain", "implementation_gap_chain", "background_gap_chain"}


def test_question_layer_ranks_relevant_document_chains() -> None:
    sys.path.insert(0, str(Path("logic-from-text").resolve()))
    from logic_from_text import chains as chains_mod
    from logic_from_text import frames as frames_mod
    from logic_from_text import graph as graph_mod
    from logic_from_text import query as query_mod

    passages = [
        {
            "passage_id": "p001",
            "section": "Intro",
            "text": "Atrial fibrillation is associated with increased stroke risk. We conducted a survey of GPs about stroke risk assessment tools. Respondents reported limited use of stroke risk assessment tools. This limited use indicates an implementation gap in thromboprophylaxis decision making.",
        }
    ]
    frames = frames_mod.frames_to_json(frames_mod.extract_frames(passages))
    graph = graph_mod.build_logic_graph(frames)
    chains = chains_mod.find_logic_chains(graph, max_depth=4, max_chains=10)

    result = query_mod.rank_chains_for_query(
        "Why might GPs have limited use of AF stroke risk assessment tools?",
        frames,
        chains,
        top_k_frames=5,
        top_k_chains=3,
    )

    assert result["query_frame"]["intents"] == ["why", "risk"]
    assert result["matched_frames"]
    assert result["supporting_chains"]
    assert result["answer_contract"]["status"] == "grounded_candidate"
    assert "stroke risk assessment tools" in result["supporting_chains"][0]["shared_anchors"]


def test_patient_fact_layer_builds_prediction_context() -> None:
    sys.path.insert(0, str(Path("logic-from-text").resolve()))
    from logic_from_text import chains as chains_mod
    from logic_from_text import frames as frames_mod
    from logic_from_text import graph as graph_mod
    from logic_from_text import patient as patient_mod

    passages = [
        {
            "passage_id": "p001",
            "section": "Guideline",
            "text": "Atrial fibrillation is associated with increased stroke risk. Clinical guidelines recommend thromboprophylaxis with oral anticoagulants in AF. We conducted a survey of GPs about risk stratification tools. Respondents reported limited use of risk stratification tools.",
        }
    ]
    frames = frames_mod.frames_to_json(frames_mod.extract_frames(passages))
    graph = graph_mod.build_logic_graph(frames)
    chains = chains_mod.find_logic_chains(graph, max_depth=4, max_chains=10)
    patient_text = "78-year-old patient with atrial fibrillation, hypertension, and prior stroke. No active bleeding."

    result = patient_mod.explain_patient_prediction(patient_text, frames, chains)

    fact_values = {fact["normalized"]: fact["polarity"] for fact in result["patient_facts"]}
    assert fact_values["atrial fibrillation"] == "present"
    assert fact_values["age 75 or older"] == "present"
    assert fact_values["hypertension"] == "present"
    assert fact_values["prior stroke"] == "present"
    assert fact_values["active bleeding"] == "absent"
    assert result["prediction_context"]["status"] == "prediction_candidate"
    assert result["prediction_explanation_contract"]["status"] == "prediction_grounded_candidate"
    assert result["chain_grounding"]["supporting_chains"]
