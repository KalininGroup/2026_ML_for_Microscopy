"""Recorded sandbox sessions on disk: format, recorder and loader.

Layout of one fixture (fixtures/<specimen>/<seed>/):
    meta.json       specimen, seed, challenge used for the start state, truth, layers
    frames.jsonl    one row per recorded frame: file, purpose, controls, readouts
    frames/0000.png uint16 frames (768 x 1024)
    layers/L0.png   stitched low-mag map of the whole stage (world layer for FakeInstrument)
    layers/L1.png   stitched higher-mag patch around stage (0, 0)
    labels.json     OPTIONAL hand labels: {"targets": {challenge_id: {"x", "y", "value"?, "by", "note"}}}
                    (scripts/label.py writes it). Locate/measure truth for recorded scenes.

Ground truth recorded per fixture:
    truth_controls: every control after autoSource, autoLens, autoStigCentre, autoFocus, autoStig
                    (sandbox only). Align is judged against these.
    truth: focus_offset (= true focus - wd at map settings) + the column keys the fake uses.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from microscopy.instrument.scene import H, Layer, Scene, W

AUTOS = ("autoSource", "autoLens", "autoStigCentre", "autoFocus", "autoStig")
REPLAY_KEYS = ("mag", "stageX", "stageY", "focus", "stigX", "stigY", "srot", "rot", "tilt", "res")
COLUMN_KEYS = ("stigX", "stigY", "gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")


@dataclass
class RecordPlan:
    map_mag: float = 300.0  # whole-stage map (hfw 423 um)
    map_grid: tuple[int, int] = (3, 4)  # tiles in x, y
    detail_mag: float = 2000.0  # patch around (0, 0)
    detail_grid: tuple[int, int] = (3, 3)
    sweep_mag: float = 2000.0
    focus_offsets_m: tuple[float, ...] = (-4e-4, -2e-4, -1e-4, -5e-5, 0.0, 5e-5, 1e-4, 2e-4, 4e-4)
    stig_offsets: tuple[float, ...] = (-0.2, 0.0, 0.2)
    mag_ladder: tuple[float, ...] = (300.0, 1000.0, 3000.0, 10000.0)


def save_u16(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img, dtype=np.uint16)).save(path)


def load_u16(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path)).astype(np.uint16)


class _Recorder:
    def __init__(self, inst, out: Path):
        self.inst, self.out, self.n = inst, out, 0
        (out / "frames").mkdir(parents=True, exist_ok=True)
        self.index = (out / "frames.jsonl").open("w")

    def frame(self, purpose: str, **extra) -> tuple[np.ndarray, dict]:
        img, ro = self.inst.acquire()
        ctl = self.inst.controls()
        name = f"frames/{self.n:04d}.png"
        save_u16(self.out / name, img)
        row = {"file": name, "purpose": purpose, "controls": {k: ctl.get(k) for k in REPLAY_KEYS},
               "readouts": ro, **extra}
        self.index.write(json.dumps(row, default=float) + "\n")
        self.index.flush()
        self.n += 1
        return img, ro


def _stitch(tiles: list[tuple[float, float, np.ndarray]], pixel: float) -> tuple[np.ndarray, tuple[float, float]]:
    """Place tiles (stageX, stageY, img) on one canvas in world coordinates (srot=rot=tilt=0)."""
    xs = [-x for x, _, _ in tiles]
    ys = [-y for _, y, _ in tiles]
    x0, x1 = min(xs) - W / 2 * pixel, max(xs) + W / 2 * pixel
    y0, y1 = min(ys) - H / 2 * pixel, max(ys) + H / 2 * pixel
    cw, ch = round((x1 - x0) / pixel), round((y1 - y0) / pixel)
    canvas = np.zeros((ch, cw), np.uint16)
    for (sx, sy, img), wx, wy in zip(tiles, xs, ys, strict=True):
        c = round((wx - W / 2 * pixel - x0) / pixel)
        r = round((wy - H / 2 * pixel - y0) / pixel)
        canvas[r : r + H, c : c + W] = img[: ch - r, : cw - c]
    return canvas, ((x0 + x1) / 2, (y0 + y1) / 2)


def _grid(n: int, step: float) -> list[float]:
    return [(i - (n - 1) / 2) * step for i in range(n)]


def record_fixture(inst, specimen: str, seed: int, out: Path, challenge_id: str | None = None,
                   plan: RecordPlan | None = None, log=print) -> Path:
    """Record one sandbox session into `out`. `inst` must be a SANDBOX (needs the auto procedures)."""
    from microscopy import challenges

    plan = plan or RecordPlan()
    out.mkdir(parents=True, exist_ok=True)
    rec = _Recorder(inst, out)
    t0 = time.monotonic()
    rec.frame("default")
    start_controls = None
    if challenge_id:
        challenges.apply_challenge_start(inst, challenge_id)
        rec.frame("challenge_start")
        start_controls = inst.controls()
    for a in AUTOS:
        inst.act(a)
    truth_controls = inst.controls()
    rec.frame("aligned")
    log(f"  aligned in {time.monotonic() - t0:.0f}s")

    # map settings: no rotation/tilt so tiles stitch, then re-focus at the new geometry
    inst.set(srot=0.0, rot=0.0, tilt=0.0, mag=plan.map_mag, res="1024x768")
    inst.act("autoFocus")
    inst.act("autoCB")
    map_controls = inst.controls()

    layers = []
    for name, mag, (nx, ny) in (("L0", plan.map_mag, plan.map_grid), ("L1", plan.detail_mag, plan.detail_grid)):
        inst.set(mag=mag)
        hfw = 0.127 / mag
        pixel = hfw / W
        tiles = []
        for sy in _grid(ny, H * pixel * 0.98):
            for sx in _grid(nx, W * pixel * 0.98):
                inst.set(stageX=max(min(sx, 6e-4), -6e-4), stageY=max(min(sy, 6e-4), -6e-4))
                img, ro = rec.frame(f"tile_{name}")
                st = ro.get("stage") or {}
                tiles.append((float(st.get("x", sx)), float(st.get("y", sy)), img))
        canvas, centre = _stitch(tiles, pixel)
        save_u16(out / "layers" / f"{name}.png", canvas)
        layers.append({"file": f"layers/{name}.png", "pixel_m": pixel, "center": list(centre), "mag": mag})
        log(f"  layer {name}: {canvas.shape} at {pixel * 1e9:.0f} nm/px")

    inst.set(stageX=0.0, stageY=0.0, mag=plan.sweep_mag)
    f0 = float(inst.controls()["focus"])
    for df in plan.focus_offsets_m:
        inst.set(focus=f0 + df)
        rec.frame("focus_sweep", focus_error_m=df)
    inst.set(focus=f0)
    sx0, sy0 = float(map_controls["stigX"]), float(map_controls["stigY"])
    for ds_x in plan.stig_offsets:
        for ds_y in plan.stig_offsets:
            inst.set(stigX=sx0 + ds_x, stigY=sy0 + ds_y)
            rec.frame("stig_grid", stig_error=[ds_x, ds_y])
    inst.set(stigX=sx0, stigY=sy0)
    for mag in plan.mag_ladder:
        inst.set(mag=mag)
        rec.frame("mag_ladder")
    rec.index.close()

    truth = {"focus_offset": float(map_controls["focus"]) - float(map_controls["wd"])}
    truth.update({k: float(map_controls[k]) for k in COLUMN_KEYS})
    meta = {
        "specimen": specimen, "seed": seed, "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "challenge_start": challenge_id, "start_controls": start_controls,
        "truth_controls": truth_controls, "map_controls": map_controls, "truth": truth, "layers": layers,
        "frames": rec.n, "requests": inst.ledger.requests, "writes": inst.ledger.writes,
        "wall_s": round(time.monotonic() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log(f"  {rec.n} frames, {inst.ledger.requests} requests, {meta['wall_s']}s")
    return out


def load_scene(path: Path) -> tuple[Scene, int]:
    """Scene for FakeInstrument from a fixture directory. Recorded frames replay exactly."""
    meta = json.loads((path / "meta.json").read_text())
    layers = []
    for lay in meta["layers"]:
        img = load_u16(path / lay["file"]).astype(np.float32) / 65535.0
        layers.append(Layer(img, float(lay["pixel_m"]), tuple(lay["center"])))
    frames = []
    index = path / "frames.jsonl"
    if index.exists():
        for line in index.read_text().splitlines():
            row = json.loads(line)
            if (path / row["file"]).exists():
                row["image"] = load_u16(path / row["file"])
                frames.append(row)
    targets = {}
    if (path / "labels.json").exists():
        targets = json.loads((path / "labels.json").read_text()).get("targets", {})
    initial = {k: v for k, v in (meta.get("map_controls") or {}).items() if k not in ("specimen", "seed")}
    scene = Scene(name=f"fixture:{meta['specimen']}/{meta['seed']}", layers=layers, truth=meta["truth"],
                  targets=targets, frames=frames, initial=initial,
                  background=float(np.median(layers[0].image)) if layers else 0.25)
    return scene, int(meta["seed"])


def fixture_dirs(root: Path, specimens=None, seeds=None) -> list[Path]:
    out = []
    for meta in sorted(root.glob("*/*/meta.json")):
        d = meta.parent
        if specimens and d.parent.name not in specimens:
            continue
        if seeds and int(d.name) not in seeds:
            continue
        out.append(d)
    return out
