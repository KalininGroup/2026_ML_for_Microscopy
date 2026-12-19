"""Fit mystery-A, or synthetic mystery instruments with known answers, and write the results.

    python -m calib37.run mystery                 # fits mystery-A -> results/mystery-A.profile.json and fit.json
    python -m calib37.run synthetic --n 4 --seed 11   # synthetic instruments, scored like the real one
"""
import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import estimate as E
from . import pixels as PX
from . import twin as T

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
README = json.loads((T.DATA / "README.json").read_text())
ALLOWED = {k: v["allowed"] for k, v in README["fit_these"].items()}

_spec = importlib.util.spec_from_file_location("score_profile", T.DATA.parents[1] / "score_profile.py")
SCORE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SCORE)


def fit_all(data, base, log=print, curvature=True):
    t0 = time.time()
    out = {}
    fd = PX.fit_diffraction(data["diffraction"], base)
    out["diffraction"] = fd
    prof = {**base, "camLCal": fd["camLCal"], "ellip": fd["ellip"], "ellipAng": fd["ellipAng"]}
    log(f"diffraction {time.time() - t0:.0f}s {fd}")
    fs = PX.fit_stem(data["stem"], prof)
    prof.update(magCal=fs["magCal"], scanAspect=fs["scanAspect"], scanShear=fs["scanShear"], sourceSize=fs["sourceSize"])
    log(f"stem {time.time() - t0:.0f}s {fs}")
    ft = PX.fit_tem(data["series"], prof, data["defoci"])
    log(f"tem {time.time() - t0:.0f}s {ft}")
    # the magnification from both image types together, then the other parameters again at it (twice)
    steps = []
    for half in (1e-3, 5e-5):
        tq = [ft["CsUnc"], ft["focal_spread_A"], ft["convTEM"]]
        m, info = PX.refine_mag(data["series"], data["stem"], prof, data["defoci"], tq,
                                [fs["magCal"], fs["scanAspect"], fs["scanShear"], fs["sourceSize"]], half)
        prof["magCal"] = m
        fs = PX.fit_stem(data["stem"], prof, x0=[m, fs["scanAspect"], fs["scanShear"], fs["sourceSize"]], fix_mag=True)
        prof.update(scanAspect=fs["scanAspect"], scanShear=fs["scanShear"], sourceSize=fs["sourceSize"])
        ft = PX.fit_tem(data["series"], prof, data["defoci"], x0=tq)
        steps.append(info)
        log(f"magnification {time.time() - t0:.0f}s {info} stem {fs} tem {ft}")
    out["stem"], out["tem"], out["magnification_steps"] = fs, ft, steps
    sd = {}
    if curvature:
        f = lambda q: PX.diff_dev(data["diffraction"], base, q)
        e, a = fd["ellip"], math.radians(fd["ellipAng"])
        s, _ = PX.curvature_sd(f, [fd["camLCal"], e * math.cos(2 * a), e * math.sin(2 * a)], [2e-4, 4e-4, 4e-4])
        sd.update(camLCal=s[0], ellip=math.hypot(s[1], s[2]) / math.sqrt(2),
                  ellipAng=math.degrees(math.hypot(s[1], s[2]) / math.sqrt(2) / max(2 * e, 1e-9)))
        j, _ = PX.joint_sd(data["series"], data["stem"], prof, data["defoci"], [ft["CsUnc"], ft["focal_spread_A"], ft["convTEM"]],
                           [fs["magCal"], fs["scanAspect"], fs["scanShear"], fs["sourceSize"]])
        sd.update(j)
        log(f"curvature {time.time() - t0:.0f}s {sd}")
    D_sd = sd.get("focal_spread_A", 0.5)
    split = E.split_focal_spread(ft["focal_spread_A"], max(D_sd, 0.05), ALLOWED)
    out["focal_spread_split"] = split
    profile = {**prof, "CsUnc": ft["CsUnc"], "convTEM": ft["convTEM"], "Cc": split["Cc"], "dE": split["dE"]}
    out["sd"] = sd
    out["seconds"] = round(time.time() - t0, 1)
    return profile, out


def clean_profile(profile, name):
    keep = {k: v for k, v in profile.items() if not isinstance(v, (dict, list))}
    keep["name"] = name
    keep["calibrated"] = {}
    for k in ("magCal", "camLCal", "scanAspect", "ellip", "sourceSize", "CsUnc", "Cc", "dE", "convTEM"):
        keep[k] = round(float(keep[k]), 6)
    for k in ("ellipAng", "scanShear"):
        keep[k] = round(float(keep[k]), 3)
    return keep


def mystery():
    RES.mkdir(exist_ok=True)
    base = T.base_profile()
    data = T.load_mystery()
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    profile, out = fit_all(data, base, log)
    prof = clean_profile(profile, "Twin of mystery-A (Twin Referee calibration)")
    (RES / "mystery-A.profile.json").write_text(json.dumps(prof, indent=1) + "\n")
    (RES / "mystery-A.fit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: prof[k] for k in T.FIT}, indent=1))


def synthetic(n, seed, tag):
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    base = T.base_profile()
    rows = []
    path = RES / f"synthetic_{tag}.json"
    for i in range(n):
        truth = {k: float(rng.uniform(*ALLOWED[k])) for k in ALLOWED}
        pr = {**base, **truth}
        data = dict(series=np.array([T.noisy(x, rng) for x in T.sim_tem(pr)]), defoci=T.DEFOCI,
                    diffraction=T.noisy(T.sim_diffraction(pr), rng), stem=T.noisy(T.sim_stem(pr), rng))
        profile, out = fit_all(data, base, log=lambda s: None, curvature=True)
        mine = {k: profile[k] for k in T.FIT}
        sc = SCORE.score(mine, truth)
        D_true = E.focal_spread(truth["Cc"], truth["dE"])
        rows.append(dict(truth=truth, fit=mine, score=sc, D_true=D_true, D_fit=out["tem"]["focal_spread_A"], sd=out["sd"],
                         deviance_per_px={k: out[k]["deviance_per_px"] for k in ("tem", "stem", "diffraction")}, seconds=out["seconds"]))
        path.write_text(json.dumps(rows, indent=1) + "\n")
        print(f"[{tag}] {i + 1}/{n} total {sc['total']} {sc['per_parameter']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["mystery", "synthetic"])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--tag", default="a")
    a = ap.parse_args()
    if a.what == "mystery":
        mystery()
    else:
        synthetic(a.n, a.seed, a.tag)
