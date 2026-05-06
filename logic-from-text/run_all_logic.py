"""Run logic-from-text over all document passage files used by the frontend."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "logic-from-text" / "run_logic_pipeline.py"

DATASETS = {
    "synthetic": "gm-vae/data/docs/pneumonia_passages.json",
    "hatton": "gm-vae/data/docs/hatton2026_cap_cdss_passages.json",
    "antoon": "gm-vae/data/docs/antoon2025_cap_antibiotics_passages.json",
    "levy2008_sepsis_guidelines": "gm-vae/data/docs/levy2008_sepsis_guidelines_passages.json",
    "weiss2020_pediatric_sepsis": "gm-vae/data/docs/weiss2020_pediatric_sepsis_passages.json",
    "reddy2024_hfpef": "gm-vae/data/docs/reddy2024_hfpef_passages.json",
    "kalantar2023_ckd": "gm-vae/data/docs/kalantar2023_ckd_passages.json",
    "pastori2022_afib": "gm-vae/data/docs/pastori2022_afib_passages.json",
    "saha2025_cardiovascular": "gm-vae/data/docs/saha2025_cardiovascular_passages.json",
}


def mirror_public(dataset_id: str) -> None:
    source_dir = ROOT / "logic-from-text" / "results" / dataset_id
    target_dir = ROOT / "frontend" / "public" / "logic-from-text" / dataset_id
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("logic_summary.json", "logic_chains.json", "logic_graph.json"):
        shutil.copy2(source_dir / name, target_dir / name)


def main() -> None:
    for dataset_id, input_path in DATASETS.items():
        print(f"[logic] {dataset_id}")
        output_dir = ROOT / "logic-from-text" / "results" / dataset_id
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--input",
                str(ROOT / input_path),
                "--output-dir",
                str(output_dir),
            ],
            check=True,
        )
        mirror_public(dataset_id)


if __name__ == "__main__":
    main()
