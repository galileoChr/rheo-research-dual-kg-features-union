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
