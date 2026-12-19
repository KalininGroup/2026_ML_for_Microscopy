"""Visit a list of places on sandbox specimens and save a sharp image of each (data scouting for segmentation).

Sandbox only: uses the auto procedures, never starts or submits a challenge. connect() closes your open sandbox.

    uv run python scripts/scout.py shots.json runs/sam/scout

shots.json: [{"specimen", "seed", "name", "x_um", "y_um", "hfw_um", "set": {control: value}?}, ...]
x_um/y_um are WORLD coordinates (0, 0 = stage centre, +x right, +y down in the image); stage = -world.
Writes <out>/<specimen>/<seed>/<name>.png (uint16), one row per image in shots.jsonl, and a contact sheet.
"""

from __future__ import annotations

import json
import sys
import time
from functools import partial
from itertools import groupby
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageDraw

from microscopy.instrument import connect
from microscopy.instrument.fixtures import AUTOS, load_u16, save_u16


def to_u8(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [0.5, 99.5])
    return (np.clip((img.astype(float) - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)


def contact_sheet(items: list[tuple[str, np.ndarray]], path: Path, cols: int = 3, w: int = 512) -> None:
    h = w * 3 // 4
    rows = -(-len(items) // cols)
    sheet = Image.new("L", (cols * w, rows * (h + 18)))
    draw = ImageDraw.Draw(sheet)
    for i, (title, img) in enumerate(items):
        x, y = i % cols * w, i // cols * (h + 18)
        draw.text((x + 4, y + 3), title, fill=255)
        sheet.paste(Image.fromarray(to_u8(img)).resize((w, h), Image.Resampling.BOX), (x, y + 18))
    sheet.save(path)


def retry_busy(fn, *args, **kwargs):
    """Wait out a busy or unreachable server, about 10 min at most. Only for calls that are safe to repeat."""
    for pause in (5, 10, 20, 30, 60, 60, 120, 120, 180):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if getattr(e, "status", None) not in (502, 503, 504) and not isinstance(e, httpx.TransportError):
                raise
            print(f"  server busy or unreachable ({type(e).__name__}), waiting {pause} s", flush=True)
            time.sleep(pause)
    return fn(*args, **kwargs)


def main() -> int:
    shots = json.loads(Path(sys.argv[1]).read_text())
    root = Path(sys.argv[2])
    for (specimen, seed), group in groupby(shots, key=lambda s: (s["specimen"], s["seed"])):
        out = root / specimen / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        todo = [s for s in group if not (out / f"{s['name']}.png").exists()]  # rerun = resume
        if not todo:
            continue
        inst = retry_busy(connect, specimen=specimen, seed=seed)
        inst._call = partial(retry_busy, inst._call)
        try:
            for a in AUTOS:
                inst.act(a)
            base = inst.controls()
            with (out / "shots.jsonl").open("a") as log:
                for s in todo:
                    extra = s.get("set", {})
                    inst.set(srot=0.0, rot=0.0, tilt=0.0, mag=0.127 / (s["hfw_um"] * 1e-6),
                             stageX=-s["x_um"] * 1e-6, stageY=-s["y_um"] * 1e-6)
                    if extra:
                        inst.set(**extra)
                    # changing the beam (hv, spot, ...) shifts the column alignment, so redo all of it then
                    for a in (AUTOS if extra else ("autoFocus", "autoStig")) + ("autoCB",):
                        inst.act(a)
                    # the auto procedures end mid-scan: let that stale frame finish, then take a fresh full one
                    inst.wait(2 * float(inst.readouts()["frameTime"]) + 0.1)
                    img, ro = inst.acquire()
                    row = json.dumps({**s, "readouts": ro, "controls": inst.controls()}, default=float)
                    save_u16(out / f"{s['name']}.png", img)  # after the last request: an image always has its row
                    log.write(row + "\n")
                    log.flush()
                    print(f"{specimen}/{seed} {s['name']}: pixel {ro['pixel'] * 1e9:.1f} nm", flush=True)
                    if extra:
                        inst.set(**{k: base[k] for k in extra})
        finally:
            print(f"{specimen}/{seed}: {inst.ledger.requests} requests, {inst.ledger.elapsed_s:.0f} s, "
                  f"touch alarms {inst.ledger.touch_alarms}", flush=True)
            inst.s.close()
            rows = [json.loads(line) for line in (out / "shots.jsonl").read_text().splitlines()]
            contact_sheet([(f"{r['name']}  {r['hfw_um']} um wide  {r.get('set', '')}", load_u16(out / f"{r['name']}.png"))
                           for r in rows], out / "sheet.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
