"""Structured JSON logger. All output goes to stderr. stdout is for human summaries only."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Any


def _emit(level: str, module: str, step: str, msg: str, **kwargs: Any) -> None:
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "level": level,
        "module": module,
        "step": step,
        "msg": msg,
    }
    record.update(kwargs)
    print(json.dumps(record), file=sys.stderr, flush=True)


def info(module: str, step: str, msg: str, **kwargs: Any) -> None:
    _emit("INFO", module, step, msg, **kwargs)


def progress(module: str, step: str, msg: str, **kwargs: Any) -> None:
    _emit("PROGRESS", module, step, msg, **kwargs)


def warn(module: str, step: str, msg: str, **kwargs: Any) -> None:
    _emit("WARN", module, step, msg, **kwargs)


def error(module: str, step: str, msg: str, suggestion: str = "", **kwargs: Any) -> None:
    _emit("ERROR", module, step, msg, suggestion=suggestion, **kwargs)


def result(module: str, step: str, msg: str, **kwargs: Any) -> None:
    _emit("RESULT", module, step, msg, **kwargs)
