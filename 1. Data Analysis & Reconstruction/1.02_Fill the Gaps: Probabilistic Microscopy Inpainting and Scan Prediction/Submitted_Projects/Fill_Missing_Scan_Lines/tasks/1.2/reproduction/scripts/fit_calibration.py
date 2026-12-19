#!/usr/bin/env python3
"""Fit the conformal std scales on the calibration acquisitions only.

Usage: python scripts/fit_calibration.py [--methods linear bridge2d unet] [--replay]
Static methods: calib split x full organizer mask suite (CLI base seed 1; evaluation uses base 0).
Replay reconstructors (--replay): calib sequence num2/s0, all budgets; one scale set per schedule class,
because an adaptive schedule leaves its wide gaps only where the surface is flat:
  replay:<recon>:fixed     interleaved + uniform schedules
  replay:<recon>:adaptive  the adaptive schedule (fillgaps/policy.json)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fillgaps import data, masks, methods, uncertainty as U, replay as RP

FRACTIONS = [0.1, 0.125, 0.2, 0.25, 0.375, 0.5, 0.75]
ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="*", default=["linear", "bridge2d"])
ap.add_argument("--replay", nargs="*", default=None)
ap.add_argument("--out", default=str(methods.CAL_PATH))
a = ap.parse_args()
out = Path(a.out)
cals = U.load(out) if out.exists() else {}
rng = np.random.default_rng(0)
for mn in a.methods:
    f, c = methods.get(mn, calibrated=False), U.Calibrator()
    for r in data.images("calib"):
        g = data.load(r["name"])
        for mid in masks.SUITE:
            m = masks.make(mid, r["name"], g.shape, base=1)
            if not m.any() or m.all():
                continue
            rec, std = f(np.where(m, np.nan, g), m)
            c.add(std, np.abs(g - rec), m, rng)
    cals[mn] = c.fit()
    print(mn, np.round(c.scale, 3), c.n, flush=True)
if a.replay is not None:
    from fillgaps import registry
    recons = registry.RECONS
    for rn in (a.replay or list(recons)):
        for cls, pols in registry.SCHEDULE_CLASSES.items():
            c = U.Calibrator()
            for seq, recs in data.sequences("calib").items():
                frames = [data.load(r["name"]) for r in recs]
                for fr in FRACTIONS:
                    def score(t, rec, std, mask, frames=frames):
                        obs = np.where(mask, 0.0, frames[t])
                        c.add(U.floor_std(std, obs, mask), np.abs(frames[t] - rec), mask, rng, n=1500)
                        return {}
                    for pol in pols:
                        RP.replay(frames, [r["name"] for r in recs], registry.policy_factory(pol)(None), recons[rn](), fr, score)
            cals[f"replay:{rn}:{cls}"] = c.fit()
            print(f"replay:{rn}:{cls}", np.round(c.scale, 3), c.n, flush=True)
out.parent.mkdir(parents=True, exist_ok=True)
U.save(cals, out)
