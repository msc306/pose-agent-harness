"""Trace of a run as JSON Lines: one event per line, appended as it happens."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

MAX_TEXT = 2000


def _shorten(value: Any) -> Any:
    """Keep the trace readable: cut long strings and never store inline image data."""
    if isinstance(value, str):
        if value.startswith("data:"):
            return f"<inline data, {len(value)} characters>"
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + f"… <{len(value) - MAX_TEXT} more characters>"
    if isinstance(value, dict):
        return {key: _shorten(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_shorten(item) for item in value]
    return value


class Trace:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **data: Any) -> None:
        record = {"ts": round(time.time(), 3), "event": kind, **_shorten(data)}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
