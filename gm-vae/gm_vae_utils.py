"""Shared utilities for GM-VAE Phase 0 scripts."""

from __future__ import annotations

import json
import pickle
import re
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "rf2_dir": "/path/to/SnomedCT_RF2/Snapshot/",
        "source": "snomed_ct",
        "graph_path": "gm-vae/data/snomed_graph.gpickle",
        "stats_path": "gm-vae/data/snomed_graph_stats.json",
        "motifs_path": "gm-vae/data/motifs.json",
        "motif_summary_path": "gm-vae/data/motif_summary.json",
        "motif_validation_path": "gm-vae/data/motif_validation.txt",
        "motif_significance_path": "gm-vae/data/motif_significance.json",
    },
    "motif_extraction": {
        "min_support": 50,
        "max_motif_size": 3,
        "method": "enumeration",
        "max_examples_per_motif": 5,
    },
    "validation": {
        "n_random_graphs": 100,
        "significance_threshold": 3.0,
        "random_seed": 13,
        "top_k": 50,
    },
    "figures": {
        "frequency_vs_complexity": "gm-vae/figures/motif_frequency_vs_complexity.png",
    },
}


def log_json(level: str, module: str, step: str, msg: str, **kwargs: Any) -> None:
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "level": level,
        "module": module,
        "step": step,
        "msg": msg,
    }
    record.update(kwargs)
    print(json.dumps(record), file=sys.stderr, flush=True)


def deep_update(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    config_path = Path(path)
    if not config_path.exists():
        return config
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read config.yaml") from exc
    loaded = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return deep_update(config, loaded)


def write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def save_graph(graph: Any, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_graph(path: str | Path) -> Any:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def extract_semantic_tag(fsn_text: str | None) -> str:
    if not fsn_text:
        return "unknown"
    match = re.search(r"\(([^)]+)\)\s*$", fsn_text)
    return match.group(1) if match else "unknown"


def strip_semantic_tag(fsn_text: str | None) -> str:
    if not fsn_text:
        return ""
    return re.sub(r"\s*\([^)]+\)\s*$", "", fsn_text).strip()


def normalize_rel_type(term: str | None, fallback: str) -> str:
    if not term:
        return fallback
    text = strip_semantic_tag(term) or term
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").upper()
    return text or fallback
