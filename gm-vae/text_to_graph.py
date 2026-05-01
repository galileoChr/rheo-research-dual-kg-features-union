"""Clinical text to partial SNOMED graph conversion."""

from __future__ import annotations

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import networkx as nx

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generate_assemblies import decompose_ego_graph  # noqa: E402
from gm_vae_utils import load_config, load_graph, log_json, write_json  # noqa: E402

STOPWORDS = {
    "a",
    "an",
    "and",
    "affecting",
    "female",
    "male",
    "old",
    "patient",
    "the",
    "with",
    "year",
}

TAG_PRIORITY = {
    "disorder": 5,
    "finding": 4,
    "body structure": 4,
    "morphologic abnormality": 3,
    "substance": 2,
    "organism": 2,
}


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def build_term_index(graph: nx.DiGraph) -> list[dict[str, str]]:
    return [
        {
            "sctid": str(node),
            "term": data.get("preferred_term", ""),
            "normalized": normalize_text(data.get("preferred_term", "")),
            "semantic_tag": data.get("semantic_tag", "unknown"),
        }
        for node, data in graph.nodes(data=True)
        if data.get("preferred_term")
    ]


def extract_candidate_phrases(text: str) -> list[str]:
    normalized = normalize_text(text)
    tokens = normalized.split()
    phrases = set()
    for n in range(1, min(6, len(tokens)) + 1):
        for i in range(0, len(tokens) - n + 1):
            span = tokens[i:i + n]
            if all(token in STOPWORDS for token in span):
                continue
            if span[0] in STOPWORDS or span[-1] in STOPWORDS:
                continue
            phrases.add(" ".join(span))
    return sorted(phrases, key=lambda phrase: (-len(phrase.split()), phrase))


def fuzzy_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.92
    if a.rstrip("s") in b or b.rstrip("s") in a:
        return 0.92
    return SequenceMatcher(None, a, b).ratio()


def match_sort_key(item: dict[str, str], score: float) -> tuple[float, int, int]:
    return (
        score,
        TAG_PRIORITY.get(item.get("semantic_tag", "unknown"), 0),
        -len(item.get("normalized", "").split()),
    )


def link_entities(
    text: str,
    term_index: list[dict[str, str]],
    threshold: float = 0.88,
    max_entities: int = 10,
) -> list[dict[str, Any]]:
    phrases = extract_candidate_phrases(text)
    exact_by_norm: dict[str, list[dict[str, str]]] = {}
    by_first_token: dict[str, list[dict[str, str]]] = {}
    for item in term_index:
        exact_by_norm.setdefault(item["normalized"], []).append(item)
        first = item["normalized"].split(" ", 1)[0] if item["normalized"] else ""
        if first:
            by_first_token.setdefault(first, []).append(item)
    matches: dict[str, dict[str, Any]] = {}
    for phrase in phrases:
        exact_items = exact_by_norm.get(phrase) or exact_by_norm.get(phrase.rstrip("s"))
        if phrase in {"lung", "lungs"}:
            exact_items = exact_by_norm.get("lung structure") or exact_items
        if exact_items:
            for best in exact_items[:3]:
                prior = matches.get(best["sctid"])
                if prior is None or prior["score"] < 1.0:
                    matches[best["sctid"]] = {
                            "sctid": best["sctid"],
                            "term": best["term"],
                            "semantic_tag": best["semantic_tag"],
                            "matched_phrase": phrase,
                            "score": 1.0,
                        }
            continue

        best = None
        best_score = 0.0
        first = phrase.split(" ", 1)[0] if phrase else ""
        candidate_pool = by_first_token.get(first, []) or by_first_token.get(first.rstrip("s"), [])
        phrase_len = len(phrase.split())
        candidates = [
            item
            for item in candidate_pool
            if abs(len(item["normalized"].split()) - phrase_len) <= 3
        ][:5000]
        for item in candidates:
            score = fuzzy_score(phrase, item["normalized"])
            if best is None or match_sort_key(item, score) > match_sort_key(best, best_score):
                best = item
                best_score = score
        if best and best_score >= threshold:
            prior = matches.get(best["sctid"])
            if prior is None or best_score > prior["score"]:
                matches[best["sctid"]] = {
                    "sctid": best["sctid"],
                    "term": best["term"],
                    "semantic_tag": best["semantic_tag"],
                    "matched_phrase": phrase,
                    "score": best_score,
                }
    return sorted(
        matches.values(),
        key=lambda item: (-item["score"], -TAG_PRIORITY.get(item["semantic_tag"], 0), item["term"]),
    )[:max_entities]


def shared_neighborhood_graph(graph: nx.DiGraph, sctids: list[str]) -> nx.DiGraph:
    valid = [sctid for sctid in sctids if graph.has_node(sctid)]
    nodes = set(valid)
    for sctid in valid:
        successors = set(graph.successors(sctid))
        predecessors = set(graph.predecessors(sctid))
        nodes.update(successors)
        nodes.update(predecessors)
    for left in valid:
        left_neighbors = set(graph.successors(left)) | set(graph.predecessors(left))
        for right in valid:
            if left == right:
                continue
            right_neighbors = set(graph.successors(right)) | set(graph.predecessors(right))
            nodes.update(left_neighbors.intersection(right_neighbors))
    return graph.subgraph(nodes).copy()


def text_to_partial_graph(
    text: str,
    graph: nx.DiGraph,
    vocabulary: list[dict[str, Any]] | None = None,
    threshold: float = 0.88,
) -> dict[str, Any]:
    entities = link_entities(text, build_term_index(graph), threshold=threshold)
    partial = shared_neighborhood_graph(graph, [entity["sctid"] for entity in entities])
    assembly = None
    if vocabulary and entities:
        # Use the first matched entity as the center for a partial motif sequence.
        assembly = decompose_ego_graph(partial, entities[0]["sctid"], vocabulary, radius=2, max_ego_nodes=80)
    return {
        "input": text,
        "entities": entities,
        "partial_graph": {
            "nodes": partial.number_of_nodes(),
            "edges": partial.number_of_edges(),
        },
        "assembly": assembly,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--text", required=True)
    parser.add_argument("--graph")
    parser.add_argument("--vocabulary")
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    graph = load_graph(args.graph or config["data"]["graph_path"])
    vocabulary = None
    vocab_path = Path(args.vocabulary or config["data"]["motif_vocabulary_path"])
    if vocab_path.exists():
        vocabulary = json.loads(vocab_path.read_text())
    result = text_to_partial_graph(args.text, graph, vocabulary)
    if args.output:
        write_json(args.output, result)
    log_json(
        "RESULT",
        "text_to_graph",
        "convert",
        "Text converted to partial graph",
        entities=len(result["entities"]),
        nodes=result["partial_graph"]["nodes"],
        edges=result["partial_graph"]["edges"],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
