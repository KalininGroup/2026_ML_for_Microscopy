"""Turn clean sandbox images + geometry into many challenge-like training frames with exact masks.

    PYTHONPATH=src uv run python -m microscopy.segment.crops segmentation/geometry/soimems-1.json \
        runs/sam/scout runs/sam/crops --n 40

Each frame is a random view (zoom, scan rotation, stage rotation, tilt) of ONE clean flat image, then blurred and
made noisy. The mask is painted from the geometry at the same world positions, so it stays sharp and exact.
Ranges follow the public challenge start settings in docs/challenges.json.

Not modelled: side walls that appear when tilted, and how contrast changes with beam voltage or detector.
Those need real sandbox images.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from microscopy.instrument.fixtures import load_u16, save_u16
from microscopy.segment.geometry import overlay, paint

H, W = 768, 1024
HFW_UM = (60.0, 220.0)  # challenge starts: 88-170 um
MAX_UPSAMPLE = 3.0  # how far a source may be enlarged beyond its own pixels
MIN_CONTEXT = 0.02  # frames showing fingers must show this much of what they attach to
# blur sigma in um, electrons per pixel, tilt in rad, chance of a 512x384 scan
LEVELS = {
    "mild": {"blur": (0.0, 0.15), "electrons": (15, 60), "tilt": (0.0, 0.2), "half_res": 0.2},
    "medium": {"blur": (0.1, 0.5), "electrons": (4, 20), "tilt": (0.0, 0.45), "half_res": 0.5},
    "severe": {"blur": (0.4, 1.2), "electrons": (1, 5), "tilt": (0.35, 0.6), "half_res": 0.6},
}


def view_world_um(hfw: float, cx: float, cy: float, srot: float, tilt: float, rot: float, shape=(H, W)):
    """World (x, y) of each pixel: undo scan rotation, then the tilt foreshortening, then stage rotation."""
    h, w = shape
    px = hfw / w
    dx, dy = np.meshgrid((np.arange(w) - w / 2) * px, (np.arange(h) - h / 2) * px)
    c, s = math.cos(srot), math.sin(srot)
    dx, dy = c * dx - s * dy, (s * dx + c * dy) / math.cos(tilt)
    c, s = math.cos(rot), math.sin(rot)
    return c * dx - s * dy + cx, s * dx + c * dy + cy


def degrade(clean: np.ndarray, px_um: float, level: dict, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Defocus + astigmatism blur, shot noise, brightness drift, contrast, reduced scan. `clean` is in [0, 1]."""
    s1, s2 = (rng.uniform(*level["blur"]) / px_um for _ in range(2))
    img = ndimage.gaussian_filter(clean, (s1, s2), mode="nearest")
    half = rng.random() < level["half_res"]
    if half:
        img = img.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
    h = img.shape[0]
    drift = rng.uniform(0, 0.25) * np.linspace(0, 1, h)[:, None] * rng.choice((-1, 1))
    electrons = math.exp(rng.uniform(*np.log(level["electrons"])))
    img = rng.poisson(np.clip(img * (1 + drift), 0.01, None) * electrons) / electrons
    gain, offset = rng.uniform(0.6, 1.3), rng.uniform(-0.1, 0.15)
    img = np.clip((img - 0.4) * gain + 0.4 + offset, 0, 1)
    if half:
        img = img.repeat(2, 0).repeat(2, 1)
    return img, {"blur_px": [round(s1, 2), round(s2, 2)], "electrons": round(electrons, 1), "half_res": bool(half)}


def make_frame(geo: dict, sources: list[tuple[np.ndarray, dict]], level: str, rng: np.random.Generator):
    """One (uint16 image, uint8 mask, settings). sources: (clean uint16 image, readouts) pairs, flat and unrotated."""
    lv = LEVELS[level]
    cls = geo["classes"]
    fingers = [c for n, c in cls.items() if n.endswith("finger")]
    context = [cls[n] for n in ("anchor", "moving_body") if n in cls]
    for _ in range(500):
        src, ro = sources[rng.integers(len(sources))]
        sp, sw = ro["pixel"] * 1e6, ro["hfw"] * 1e6
        hfw = math.exp(rng.uniform(*np.log(HFW_UM)))
        if hfw > 0.9 * sw or hfw / W < sp / MAX_UPSAMPLE:
            continue
        sx, sy = geo.get("shifts", {}).get(ro.get("name"), (0.0, 0.0))  # measured movement of this picture, um
        x0, y0 = -ro["stage"]["x"] * 1e6 - sx, -ro["stage"]["y"] * 1e6 - sy
        v = {"hfw": hfw, "cx": x0 + rng.uniform(-0.5, 0.5) * sw, "cy": y0 + rng.uniform(-0.5, 0.5) * sw * H / W,
             "srot": rng.uniform(-math.pi, math.pi), "tilt": rng.uniform(*lv["tilt"]), "rot": rng.uniform(0, 2 * math.pi)}
        wx, wy = view_world_um(**v)
        col, row = (wx - x0) / sp + src.shape[1] / 2, (wy - y0) / sp + src.shape[0] / 2
        if col.min() < 0 or row.min() < 0 or col.max() > src.shape[1] - 1 or row.max() > src.shape[0] - 1:
            continue  # part of the view is outside the recorded image
        mask = paint(geo, wx, wy, ro.get("hv"))
        if (mask > 0).mean() < 0.03:
            continue
        if fingers and np.isin(mask, fingers).any() and np.isin(mask, context).mean() < MIN_CONTEXT:
            continue  # moving and fixed fingers can't be told apart here
        a = src.astype(np.float32) / 65535
        step = hfw / W / sp
        if step > 1:  # shrinking: average first so fine noise doesn't alias
            a = ndimage.gaussian_filter(a, 0.5 * step)
        clean = ndimage.map_coordinates(a, [row, col], order=1, mode="nearest")
        img, info = degrade(clean, hfw / W, lv, rng)
        return (img * 65535).astype(np.uint16), mask, {"level": level, **v, **info}
    raise RuntimeError("no valid view found: sources too small or too coarse for HFW_UM")


def load_sources(d: Path) -> list[tuple[np.ndarray, dict]]:
    """Flat, unrotated images of one scouting folder."""
    out = []
    for r in map(json.loads, (d / "shots.jsonl").read_text().splitlines()):
        st = r["readouts"]["stage"]
        if not (st["tilt"] or st["rot"] or r["controls"].get("srot")):
            out.append((load_u16(d / f"{r['name']}.png"), r["readouts"] | {"hv": r["controls"]["hv"], "name": r["name"]}))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("geometry", type=Path)
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--rng", type=int, default=0)
    a = p.parse_args(argv)
    geo = json.loads(a.geometry.read_text())
    sources = load_sources(a.images / geo["specimen"] / str(geo["seed"]))
    out = a.out / geo["specimen"] / str(geo["seed"])
    for sub in ("images", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.rng)
    tiles = []
    with (out / "frames.jsonl").open("w") as f:
        for i in range(a.n):
            level = list(LEVELS)[i % len(LEVELS)]
            img, mask, info = make_frame(geo, sources, level, rng)
            save_u16(out / "images" / f"{i:05d}.png", img)
            Image.fromarray(mask).save(out / "masks" / f"{i:05d}.png")
            f.write(json.dumps({"i": i, **info}, default=float) + "\n")
            if i < 9:
                tiles.append(overlay(img, mask, geo["classes"]).resize((512, 384)))
    sheet = Image.new("RGB", (512 * 3, 384 * max(1, -(-len(tiles) // 3))))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i % 3 * 512, i // 3 * 384))
    sheet.save(out / "check.png")
    print(f"{a.n} frames -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
