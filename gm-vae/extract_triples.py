"""Extract medical entity triples from clinical passages via Gemini Flash."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import log_json, write_json

VALID_ENTITY_TYPES = {
    "disorder", "finding", "body_structure", "organism", "substance",
    "procedure", "morphologic_abnormality", "qualifier_value",
}

VALID_PREDICATES = {
    "IS_A", "FINDING_SITE", "ASSOCIATED_MORPHOLOGY", "CAUSATIVE_AGENT",
    "HAS_ACTIVE_INGREDIENT", "METHOD", "TREATS", "CONTRAINDICATES",
    "HAS_CLINICAL_FINDING", "OCCURS_IN", "SEVERITY", "RISK_FACTOR_FOR",
    "INDICATES", "DIAGNOSED_BY",
}

EXTRACTION_PROMPT = """\
You are a medical knowledge graph extraction system.

Given the following passage from a clinical guideline, extract ALL medical entities
and their relationships.

Rules:
1. Every entity must be classified as one of these SNOMED semantic types:
   disorder, finding, body_structure, organism, substance, procedure,
   morphologic_abnormality, qualifier_value

2. Every relationship must use one of these types:
   IS_A, FINDING_SITE, ASSOCIATED_MORPHOLOGY, CAUSATIVE_AGENT,
   HAS_ACTIVE_INGREDIENT, METHOD, TREATS, CONTRAINDICATES,
   HAS_CLINICAL_FINDING, OCCURS_IN, SEVERITY, RISK_FACTOR_FOR,
   INDICATES, DIAGNOSED_BY

3. Output ONLY valid JSON. No preamble, no markdown, no explanation.

4. Each triple must include the exact quote from the passage that supports it.

Passage:
{passage_text}

Output format:
{{
  "entities": [
    {{"text": "pneumonia", "type": "disorder"}},
    {{"text": "Streptococcus pneumoniae", "type": "organism"}}
  ],
  "triples": [
    {{
      "subject": "pneumonia",
      "subject_type": "disorder",
      "predicate": "CAUSATIVE_AGENT",
      "object": "Streptococcus pneumoniae",
      "object_type": "organism",
      "evidence": "most commonly caused by Streptococcus pneumoniae"
    }}
  ]
}}"""


def call_gemini(client, model: str, passage_text: str, retries: int = 1) -> dict | None:
    prompt = EXTRACTION_PROMPT.format(passage_text=passage_text)
    for attempt in range(retries + 1):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            text = response.text.strip()
            if text.startswith("```"):
                text = "\n".join(text.split("\n")[1:])
            if text.endswith("```"):
                text = "\n".join(text.split("\n")[:-1])
            return json.loads(text)
        except json.JSONDecodeError:
            if attempt < retries:
                time.sleep(1)
                continue
            return None
        except Exception as e:
            log_json("ERROR", "extract", "api", str(e))
            if attempt < retries:
                time.sleep(2)
                continue
            return None
    return None


def validate_result(result: dict) -> dict:
    entities = [
        e for e in result.get("entities", [])
        if e.get("text") and e.get("type") in VALID_ENTITY_TYPES
    ]
    triples = [
        t for t in result.get("triples", [])
        if (
            t.get("subject") and t.get("object")
            and t.get("predicate") in VALID_PREDICATES
            and t.get("subject_type") in VALID_ENTITY_TYPES
            and t.get("object_type") in VALID_ENTITY_TYPES
        )
    ]
    return {"entities": entities, "triples": triples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="gm-vae/data/docs/pneumonia_passages.json")
    parser.add_argument("--output", default="gm-vae/data/extracted_triples.json")
    parser.add_argument("--stats-output", default="gm-vae/data/extraction_stats.json")
    parser.add_argument("--env", default="oc-lrt/.env", help="Path to .env file with GEMINI_API_KEY")
    args = parser.parse_args()

    # Load API key from .env if not already in environment
    if not os.environ.get("GEMINI_API_KEY"):
        env_path = Path(args.env)
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("GEMINI_API_KEY="):
                    os.environ["GEMINI_API_KEY"] = line.split("=", 1)[1].strip()
                    break

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY not found. Set it in environment or oc-lrt/.env", file=sys.stderr)
        sys.exit(1)

    try:
        from google import genai
    except ImportError:
        print("google-genai not installed. Run: pip install google-genai", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    model = "gemini-2.5-flash"

    passages = json.loads(Path(args.input).read_text())
    results = []
    total_entities = 0
    total_triples = 0
    predicate_dist: dict[str, int] = {}
    entity_type_dist: dict[str, int] = {}

    for i, passage in enumerate(passages):
        print(f"[{i+1}/{len(passages)}] {passage['passage_id']} — {passage['section']}", flush=True)
        raw = call_gemini(client, model, passage["text"])
        if raw is None:
            log_json("WARN", "extract", "passage", "Extraction failed", passage_id=passage["passage_id"])
            raw = {"entities": [], "triples": []}

        validated = validate_result(raw)
        for t in validated["triples"]:
            t["passage_id"] = passage["passage_id"]
        for e in validated["entities"]:
            entity_type_dist[e["type"]] = entity_type_dist.get(e["type"], 0) + 1
        for t in validated["triples"]:
            predicate_dist[t["predicate"]] = predicate_dist.get(t["predicate"], 0) + 1

        total_entities += len(validated["entities"])
        total_triples += len(validated["triples"])
        results.append({
            "passage_id": passage["passage_id"],
            "section": passage["section"],
            "entities": validated["entities"],
            "triples": validated["triples"],
        })
        time.sleep(1)  # 1 req/sec

    stats = {
        "total_passages": len(passages),
        "total_entities": total_entities,
        "total_triples": total_triples,
        "triples_per_passage_mean": round(total_triples / max(1, len(passages)), 2),
        "predicate_distribution": dict(sorted(predicate_dist.items(), key=lambda x: -x[1])),
        "entity_type_distribution": dict(sorted(entity_type_dist.items(), key=lambda x: -x[1])),
    }

    write_json(args.output, results)
    write_json(args.stats_output, stats)
    log_json("RESULT", "extract", "done", "Extraction complete",
             passages=len(passages), triples=total_triples, entities=total_entities)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
