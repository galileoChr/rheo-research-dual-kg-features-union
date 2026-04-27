"""
Task 2: Generate embeddings for SNOMED concept strings via Gemini Embedding API.

Reads snomed_1k_strings.json, calls Gemini in batches,
saves embeddings_structured.npy, embeddings_clinical.npy, and concept_index.json.

Config (env vars or config.yaml):
  GEMINI_API_KEY       — required
  EMBEDDING_MODEL      — default: gemini-embedding-exp-03-07
  EMBEDDING_BATCH_SIZE — default: 50
  EMBEDDING_TASK_TYPE  — default: SEMANTIC_SIMILARITY

Usage:
  python generate_embeddings.py --input snomed_1k_strings.json --output-dir embeddings/
  python generate_embeddings.py --input snomed_1k_strings.json --output-dir embeddings/ --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

import utils.logging as log

MODULE = "embed"
PARALLEL_WORKERS = 8   # 3000 RPM limit / ~400 req/min headroom per worker


def load_config() -> dict:
    with open(Path(__file__).parent / "config.yaml") as f:
        return yaml.safe_load(f)


def _parse_retry_after(exc: Exception) -> float:
    """Extract retry delay from a 429 error message, default 65s."""
    msg = str(exc)
    import re
    m = re.search(r"retry in ([0-9.]+)s", msg, re.IGNORECASE)
    return float(m.group(1)) + 1.0 if m else 65.0


def embed_one(text: str, client, model: str, task_type: str, max_retries: int) -> list[float]:
    for attempt in range(max_retries):
        try:
            result = client.models.embed_content(
                model=model,
                contents=text,
                config={"task_type": task_type},
            )
            return result.embeddings[0].values
        except Exception as exc:
            is_rate_limit = "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)
            wait = _parse_retry_after(exc) if is_rate_limit else 2 ** attempt
            log.warn(MODULE, "embed_one", f"Attempt {attempt + 1} failed ({'rate limit' if is_rate_limit else 'error'}). Retrying in {wait:.0f}s", wait_s=wait)
            if attempt == max_retries - 1:
                raise
            time.sleep(wait)
    raise RuntimeError("unreachable")


def embed_batch(
    texts: list[str],
    client,
    model: str,
    task_type: str,
    max_retries: int,
) -> list[list[float]]:
    return [embed_one(t, client, model, task_type, max_retries) for t in texts]


def run(input_path: Path, output_dir: Path, dry_run: bool) -> None:
    cfg = load_config()
    emb_cfg = cfg["embedding"]

    model = os.environ.get("EMBEDDING_MODEL", emb_cfg["model"])
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", emb_cfg["batch_size"]))
    task_type = os.environ.get("EMBEDDING_TASK_TYPE", emb_cfg["task_type"])
    max_retries = emb_cfg["max_retries"]

    if not api_key:
        log.error(MODULE, "init", "No API key found", suggestion="Set GEMINI_API_KEY or GOOGLE_API_KEY")
        raise SystemExit(1)

    log.info(MODULE, "init", f"Embedding model: {model} | batch_size: {batch_size} | task_type: {task_type}")

    records: list[dict] = json.loads(input_path.read_text(encoding="utf-8"))
    log.info(MODULE, "load_input", f"Loaded {len(records)} concepts", path=str(input_path))

    if dry_run:
        log.info(MODULE, "dry_run", "Dry run — validating config only, no API calls made")
        print(f"[DRY RUN] Would embed {len(records)} concepts in {-(-len(records) // batch_size)} batches")
        print(f"          Model: {model} | Batch size: {batch_size} | Task: {task_type}")
        return

    from google import genai
    client = genai.Client(api_key=api_key)

    concept_index = {str(i): r["sctid"] for i, r in enumerate(records)}

    for fmt_key, fmt_label in [("string_structured", "structured"), ("string_clinical", "clinical")]:
        texts = [r[fmt_key] for r in records]
        all_embeddings: list[list[float] | None] = [None] * len(texts)
        t0 = time.time()
        done = 0

        # Submit all texts in parallel, preserve order via index
        with ThreadPoolExecutor(max_workers=PARALLEL_WORKERS) as pool:
            futures = {
                pool.submit(embed_one, text, client, model, task_type, max_retries): i
                for i, text in enumerate(texts)
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                all_embeddings[idx] = fut.result()
                done += 1
                if done % 100 == 0 or done == len(texts):
                    log.progress(
                        MODULE, "embed_batch",
                        f"[EMB] {done}/{len(texts)} {fmt_label} done",
                        done=done,
                        total=len(texts),
                        format=fmt_label,
                        elapsed_s=round(time.time() - t0, 1),
                    )

        arr = np.array(all_embeddings, dtype=np.float32)
        out_path = output_dir / f"embeddings_{fmt_label}.npy"
        np.save(out_path, arr)
        size_kb = out_path.stat().st_size / 1024
        log.info(MODULE, "save_embeddings", f"Saved {out_path}",
                 path=str(out_path), shape=list(arr.shape), size_kb=round(size_kb, 1))

    idx_path = output_dir / "concept_index.json"
    idx_path.write_text(json.dumps(concept_index, indent=2), encoding="utf-8")
    log.info(MODULE, "save_index", "Saved concept_index.json",
             path=str(idx_path), n_concepts=len(concept_index))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        log.error(MODULE, "init", f"Input not found: {args.input}",
                  suggestion="Run snomed_strings.py first")
        raise SystemExit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run(args.input, args.output_dir, args.dry_run)


if __name__ == "__main__":
    main()
