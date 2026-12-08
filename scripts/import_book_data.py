"""One-off import of the demo data from the picture book project `ml-sparen-01`.

Reads the pose prompts and the generated figure images of the book, writes
`workflow/poses/data/poses.json`, the recorded images (scaled down) and the
hand-made ratings `evals/data/ground_truth.json`.

Usage: python scripts/import_book_data.py <path to BuchGenWorkflow>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SIZE = 768

# Direction the figure should face (head and gaze): always the side of the IMAGE, as the viewer sees it.
# Set by hand from the pose text. Pages 4 and 17 (Lotti) follow the version accepted for the book instead:
# the pose text asked for "left", the book needed her to face the right side of the image.
# "any" = the pose mixes directions (body left, face right), no direction check.
EXPECTED = {
    "seite-02_milo": "right", "seite-02_lotti": "viewer", "seite-03_milo": "right", "seite-04_lotti": "right",
    "seite-05_milo": "right", "seite-06_lotti": "left", "seite-09_lotti": "right", "seite-10_milo": "left",
    "seite-11_milo": "right", "seite-13_lotti": "right", "seite-14_milo": "left", "seite-16_milo": "right",
    "seite-16_lotti": "right", "seite-17_milo": "right", "seite-17_lotti": "right", "seite-19_lotti": "right",
    "seite-20_milo": "left", "seite-23_milo": "right", "seite-24_lotti": "left", "seite-25_milo": "back",
    "seite-25_lotti": "back", "seite-27_milo": "any", "seite-28_lotti": "left",
}

# Hand ratings of the images (source: ergebnisse/figuren/README.md of the book project; directions on pages
# 4 and 17 re-rated by the author on 2026-12-08: that README names the direction from the figure's own side).
# Only deviations are listed; every other image matches its expected direction.
ACTUAL_OVERRIDE = {
    "seite-04_lotti": ("left", "faces left instead of right"),
    "seite-04_lotti_v2": ("left", "second attempt, faces left again"),
    "seite-17_lotti": ("left", "body and gaze to the left instead of right"),
    "seite-17_lotti_v2": ("left", "second attempt, faces left again"),
}
NOTES = {
    "seite-04_lotti_gespiegelt": "first attempt mirrored, accepted",
    "seite-17_lotti_gespiegelt": "first attempt mirrored, accepted",
    "seite-25_milo": "back view, but the hands float instead of resting on a sill",
    "seite-25_milo_hinten": "replacement back view, accepted",
    "seite-25_lotti_hinten": "replacement back view, accepted",
}


def main(source: Path) -> None:
    figures = source / "projekte" / "ml-sparen-01" / "ergebnisse" / "figuren"
    prompts = json.loads((figures / "prompts.json").read_text(encoding="utf-8"))
    data_dir = ROOT / "workflow" / "poses" / "data"
    rec_dir = data_dir / "recordings"
    ref_dir = data_dir / "references"
    for folder in (rec_dir, ref_dir, ROOT / "evals" / "data"):
        folder.mkdir(parents=True, exist_ok=True)

    references = {}
    for figure, rel in prompts["referenzen"].items():
        target = ref_dir / f"{figure}.png"
        Image.open(source / rel).convert("RGB").save(target)
        references[figure] = f"references/{target.name}"

    poses = []
    for item in prompts["bilder"]:
        stem = Path(item["datei"]).stem
        if stem not in EXPECTED:      # the two "_hinten" replacements are recordings, not poses of their own
            continue
        poses.append({
            "page": item["seite"], "figure": item["figur"], "scene": item["szene"],
            "pose": item["pose"], "props": item.get("props", ""), "expected_facing": EXPECTED[stem],
        })

    truth, recordings = [], {}
    for file in sorted(figures.glob("seite-*.png")):
        stem = file.stem
        page, rest = stem.removeprefix("seite-").split("_", 1)
        figure, _, variant = rest.partition("_")
        base = f"seite-{page}_{figure}"
        image = Image.open(file).convert("RGB")
        image.thumbnail((SIZE, SIZE), Image.LANCZOS)
        name = f"p{page}_{figure}{'_' + variant if variant else ''}.jpg"
        image.save(rec_dir / name, quality=90)
        expected = EXPECTED[base]
        actual, note = ACTUAL_OVERRIDE.get(stem, (expected, NOTES.get(stem, "")))
        truth.append({
            "file": name, "page": int(page), "figure": figure, "variant": variant or "first",
            "expected_facing": expected, "actual_facing": actual,
            "facing_ok": expected == "any" or expected == actual, "note": note,
        })
        if variant in ("", "v2"):     # what the image model really returned, in order of the attempts
            recordings.setdefault(f"{int(page)}_{figure}", []).append(name)

    out = {
        "source": "picture book project ml-sparen-01 (own illustrations, figures Milo and Lotti)",
        "settings": prompts["einstellungen"], "intro": prompts["intro"], "outro": prompts["outro"],
        "references": references, "poses": poses, "recordings": recordings,
    }
    (data_dir / "poses.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / "evals" / "data" / "ground_truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(poses)} poses, {len(truth)} rated images, {sum(len(v) for v in recordings.values())} recordings")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
