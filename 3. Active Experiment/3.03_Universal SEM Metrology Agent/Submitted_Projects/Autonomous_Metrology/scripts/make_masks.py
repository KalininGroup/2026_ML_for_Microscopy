"""Project one hand-checked geometry per specimen + seed onto every flat scouting image: class masks + overlays.

    PYTHONPATH=src uv run python scripts/make_masks.py segmentation/geometry/soimems-1.json runs/sam/scout

Writes masks/<name>.png (uint8 class ids, same size as the image) and overlays/<name>.png for checking by eye.
Tilted or rotated images are skipped: a flat geometry does not describe visible side walls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

from microscopy.instrument.fixtures import load_u16
from microscopy.segment.geometry import frame_world_um, overlay, paint


def main() -> int:
    geo = json.loads(Path(sys.argv[1]).read_text())
    d = Path(sys.argv[2]) / geo["specimen"] / str(geo["seed"])
    (d / "masks").mkdir(exist_ok=True)
    (d / "overlays").mkdir(exist_ok=True)
    for row in map(json.loads, (d / "shots.jsonl").read_text().splitlines()):
        st = row["readouts"]["stage"]
        if st["tilt"] or st["rot"] or row["controls"].get("srot"):
            print(f"skip {row['name']}: tilted or rotated")
            continue
        img = load_u16(d / f"{row['name']}.png")
        shift = geo.get("shifts", {}).get(row["name"], (0.0, 0.0))
        mask = paint(geo, *frame_world_um(row["readouts"], img.shape, shift=shift), row["controls"]["hv"])
        Image.fromarray(mask).save(d / "masks" / f"{row['name']}.png")
        overlay(img, mask, geo["classes"]).save(d / "overlays" / f"{row['name']}.png")
        share = {n: f"{(mask == c).mean():.1%}" for n, c in geo["classes"].items()}
        print(row["name"], share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
