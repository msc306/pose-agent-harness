"""Book data of the workflow: poses, prompt parts, reference images, recorded images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"
WORDS = {"milo": ("Milo", "him", "his", "boots"), "lotti": ("Lotti", "her", "her", "sandals")}
FACINGS = ("left", "right", "viewer", "back")


class PoseData:
    def __init__(self, data_dir: str | Path = DATA_DIR, overrides: dict[str, dict[str, Any]] | None = None):
        """`overrides` replaces fields of single poses, keyed "<page>_<figure>" (used by the evals)."""
        self.dir = Path(data_dir)
        raw = json.loads((self.dir / "poses.json").read_text(encoding="utf-8"))
        self.intro: dict[str, str] = raw["intro"]
        self.outro: str = raw["outro"]
        self.settings: dict[str, Any] = raw["settings"]
        self.references: dict[str, str] = raw["references"]
        self.recordings: dict[str, list[str]] = raw["recordings"]
        self.poses = {f"{p['page']}_{p['figure']}": dict(p) for p in raw["poses"]}
        for key, fields in (overrides or {}).items():
            self.poses[key].update(fields)

    def pose(self, page: int, figure: str) -> dict[str, Any] | None:
        return self.poses.get(f"{page}_{figure}")

    def reference(self, figure: str) -> Path:
        return self.dir / self.references[figure]

    def recording(self, page: int, figure: str, attempt: int) -> Path | None:
        """Recorded image for this attempt; when the recordings run out, the last one again."""
        files = self.recordings.get(f"{page}_{figure}")
        if not files:
            return None
        return self.dir / "recordings" / files[min(attempt, len(files)) - 1]

    def prompt(self, page: int, figure: str, correction: str = "") -> str:
        """Image prompt = fixed intro + pose + optional correction + fixed outro (same rule as the book project)."""
        pose = self.poses[f"{page}_{figure}"]
        name, pron, poss, shoes = WORDS[figure]
        outro = (
            self.outro.replace("{name}", name).replace("{pron}", pron).replace("{poss}", poss)
            .replace("shoes", shoes).replace("{props}", pose.get("props", ""))
        )
        parts = [self.intro[figure], pose["pose"]]
        if correction:
            parts.append(f"Important correction: {correction}")
        return "\n\n".join(parts + [outro])
