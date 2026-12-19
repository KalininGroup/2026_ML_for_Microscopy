"""Collect close-up frames of challenge targets, for building and checking measure offline.

SANDBOX ONLY: never calls start, submit or give_up. For each challenge it follows a scored run as closely as the
sandbox allows:
1. the challenge's public start controls + `misalign` (challenges.apply_challenge_start)
2. the column fixed by the sandbox autos (autoSource, autoLens, autoStigCentre, autoStig): align is proven live
   (docs/LANGA_LOG.md), and the autos are faster
3. OUR locate.solve, exactly as a scored run calls it (beam, stage map, recogniser, move, focus)
4. frames at several fields of view, each after autoFocus + autoStig, at the beam locate leaves

    uv run python scripts/collect_closeups.py 3 --only um-asic-pad um-lens-diameter

Output: runs/closeups/s<seed>/<challenge>/<name>.npy (uint16) + .png + index.jsonl (controls, readouts, locate).
Never collect on a holdout seed (seed % 5 == 0).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from microscopy import challenges, config, locate, trace
from microscopy.instrument import connect
from microscopy.measure.exposure import clipped, unclipped_frame
from microscopy.outage import keep_trying

UM = 1e-6
View = tuple[str, float, dict]  # name, field of view [m], extra controls
WINDOW: list[View] = [("window400", 400 * UM, {}), ("window250", 250 * UM, {}), ("window150", 150 * UM, {})]
PLAN: dict[str, list[View]] = {
    "um-asic-pad": [("fov150", 150 * UM, {}), ("fov90", 90 * UM, {})],
    **{f"um-asic-m{k}-width": WINDOW + [("fov30", 30 * UM, {}), ("fov15", 15 * UM, {}), ("fov8", 8 * UM, {})]
       for k in (1, 2, 3, 4)},
    "um-lens-diameter": [("fov450", 450 * UM, {}), ("fov380", 380 * UM, {})],
    "um-lens-pillar-diameter": [("fov15", 15 * UM, {}), ("fov8", 8 * UM, {}), ("fov4", 4 * UM, {}), ("fov2", 2 * UM, {})],
    "um-lens-period": [("fov15", 15 * UM, {})],
    "um-pic-grating-pitch": [("fov15", 15 * UM, {})],
    "um-pic-grating-duty": [("fov40", 40 * UM, {}), ("fov15", 15 * UM, {}), ("fov8", 8 * UM, {}), ("fov4", 4 * UM, {})],
    "um-pic-spiral-pitch": [("fov250", 250 * UM, {}), ("fov180", 180 * UM, {}), ("fov120", 120 * UM, {}), ("fov60", 60 * UM, {}), ("fov30", 30 * UM, {})],
    "um-pic-cladding": [("fov100", 100 * UM, {}), ("fov40", 40 * UM, {}), ("fov20", 20 * UM, {}),
                        ("fov40_t0.5", 40 * UM, {"tilt": 0.5}), ("fov20_t0.5", 20 * UM, {"tilt": 0.5})],
    # Tilt series: a sidewall's apparent size grows with sin(tilt), a top surface's shrinks with cos(tilt).
    "um-tilt-height": [(f"fov30_t{t:.1f}", 30 * UM, {"tilt": t}) for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)]
                      + [("fov15_t0.5", 15 * UM, {"tilt": 0.5})],
    "um-mems-width": [("fov30_r90", 30 * UM, {"srot": 1.5707963267948966})],
}


def collect(cid: str, seed: int, root: Path, say) -> None:
    spec = challenges.spec(cid)
    d = root / cid
    d.mkdir(parents=True, exist_ok=True)
    inst = keep_trying(lambda: connect(specimen=spec.specimen, seed=seed), "open sandbox")
    inst.retry_until_s = 1e9
    try:
        with trace.run(d / "trace", save_images=False):
            keep_trying(lambda: challenges.apply_challenge_start(inst, cid), "start state")
            for a in ("autoSource", "autoLens", "autoStigCentre", "autoStig"):
                keep_trying(lambda a=a: inst.act(a), a)
            t = time.monotonic()
            res = locate.solve(inst, challenges.briefing(cid))
            say(cid, "locate", res.answer, res.why, f"{time.monotonic() - t:.0f}s")
            at = keep_trying(inst.controls, "controls")
            idx = (d / "index.jsonl").open("a")

            def frame(name: str, **ctl) -> None:
                if ctl:
                    keep_trying(lambda: inst.set(**ctl), "view")
                    for a in ("autoFocus", "autoStig", "autoFocus"):
                        keep_trying(lambda a=a: inst.act(a), a)
                    keep_trying(lambda: inst.wait(1.0), "settle")
                img, ro = keep_trying(inst.acquire, "frame")
                save(name, img, ro)
                if max(clipped(img)) > 0.002:  # also keep an unclipped version, as measure would take it
                    keep = keep_trying(inst.controls, "controls")
                    img, ro = unclipped_frame(inst, img, ro)
                    save(name + "_u", img, ro)
                    keep_trying(lambda: inst.set(contrast=keep["contrast"], brightness=keep["brightness"]), "restore")

            def save(name: str, img, ro) -> None:
                c = keep_trying(inst.controls, "controls")
                np.save(d / f"{name}.npy", img)
                lo, hi = np.percentile(img, (0.5, 99.5))
                Image.fromarray((np.clip((img - lo) / max(hi - lo, 1), 0, 1) * 255).astype("uint8")).save(d / f"{name}.png")
                idx.write(json.dumps({"name": name, "controls": c, "readouts": ro, "locate": res.answer,
                                      "locate_why": res.why}, default=str) + "\n")
                idx.flush()
                say("  ", name, "pixel", ro.get("pixel"), "tilt", (ro.get("stage") or {}).get("tilt"))

            frame("after_locate")  # exactly what measure would start from (our focus, our stig)
            for name, fov, extra in PLAN.get(cid, []):
                base = {"stageX": at["stageX"], "stageY": at["stageY"], "mag": 0.127 / fov, "srot": 0.0, "rot": 0.0,
                        "tilt": 0.0, "res": "1024x768"}
                frame(name, **{**base, **extra})
        say(cid, "ledger", inst.ledger.snapshot())
    finally:
        try:
            inst.s.close()
        except Exception as e:  # noqa: BLE001
            say("close failed", e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.seed % config.HOLDOUT_MODULUS == 0:
        raise SystemExit("holdout seed: don't collect tuning data on it")
    t0 = time.monotonic()

    def say(*a):
        print(f"[{time.monotonic() - t0:6.1f}s]", *a, flush=True)

    root = Path(f"runs/closeups/s{args.seed}")
    for cid in args.only or list(PLAN):
        try:
            collect(cid, args.seed, root, say)
        except Exception as e:  # noqa: BLE001  one failed challenge must not lose the rest
            say(cid, "FAILED", type(e).__name__, e)


if __name__ == "__main__":
    main()
