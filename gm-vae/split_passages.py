"""Split a clinical guideline text file into numbered passages (one paragraph each)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import log_json, write_json


def split_into_passages(text: str) -> list[dict]:
    passages = []
    current_section = "Unknown"
    pid = 1

    for block in re.split(r"\n{2,}", text.strip()):
        block = block.strip()
        if not block:
            continue
        if block.startswith("[") and block.endswith("]"):
            continue
        # Strip section header from top of block if present
        first_line = block.split("\n")[0].strip()
        section_match = re.match(r"^Section:\s*(.+)$", first_line, re.IGNORECASE)
        if section_match:
            current_section = section_match.group(1).strip()
            block = "\n".join(block.split("\n")[1:]).strip()
            if not block:
                continue
        passages.append({
            "passage_id": f"p{pid:03d}",
            "text": block,
            "section": current_section,
        })
        pid += 1

    return passages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="gm-vae/data/docs/pneumonia_guideline.txt")
    parser.add_argument("--output", default="gm-vae/data/docs/pneumonia_passages.json")
    args = parser.parse_args()

    text = Path(args.input).read_text()
    passages = split_into_passages(text)

    write_json(args.output, passages)
    log_json("RESULT", "split", "passages", "Passages written",
             total=len(passages), output=args.output)
    for p in passages:
        print(f"  [{p['passage_id']}] {p['section']}: {p['text'][:80]}...")


if __name__ == "__main__":
    main()
