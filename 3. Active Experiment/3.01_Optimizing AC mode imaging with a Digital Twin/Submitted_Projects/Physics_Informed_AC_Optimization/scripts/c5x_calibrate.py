"""Challenge 5, CALIBRATION HARNESS (labelled experiments; not part of the estimator).

This is the only C5 component that changes simulated sample/tip parameters. For each
calibration sample it mounts the sample, tunes the probe, then scans one held image at a
fixed operating point while the tip radius steps through a ladder (one radius per block of
lines; the first line of each block is a settling line). Every line is saved raw (per-pixel
Height, Amplitude, Phase, MinForce, MaxForce, trace and retrace) with the settings applied.
The true radius and sample parameters are written to a separate "labels" block.

  py -3.14 scripts/c5x_calibrate.py --set cal1 [--dry-run] [--only S03,S05]

Resumable: a sample whose file exists is skipped; a crash is saved as .error.txt.
Output: results/c5x/calib/<set>/<id>.json
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

NM = 1e-9
OUT = ROOT / "results" / "c5x" / "calib"
CH = ["Height", "Amplitude", "Phase", "MinForce", "MaxForce"]
SCAN = {"points": 64, "scan_size": 1e-7, "scan_rate": 1.0, "aspect": "1:1", "scan_angle": 0.0}
LADDER = [2, 3, 5, 8, 12, 20, 30, 50, 80, 100]           # nm, calibration radii (twin accepts 2-100 nm since ~Dec 17)
INTER = [2.5, 3.6, 5.8, 9.5, 16, 26, 40, 65, 90]         # nm, intermediate radii, never in a calibration ladder


def flat(E=7e10, rough=0.0, corr=1e-9):
    return {"profile": "flat", "E_sample": E, "roughness_rms": rough, "roughness_corr": corr}


# id: (probe, A0 nm, r, params, ladder, lines per radius, order, purpose)
SETS = {
    "cal1": [   # AC240 at the deployed operating point: one physical factor at a time
        ("S01_flat_r0", "AC240", 4, 0.5, flat(rough=0.0), LADDER, 8, "up", "smooth reference"),
        ("S02_flat_r05", "AC240", 4, 0.5, flat(rough=0.5e-9), LADDER, 8, "down", "roughness series"),
        ("S03_flat_r10", "AC240", 4, 0.5, flat(rough=1.0e-9), LADDER, 8, "up", "roughness series"),
        ("S04_flat_r20", "AC240", 4, 0.5, flat(rough=2.0e-9), LADDER, 8, "down", "roughness series"),
        ("S05_flat_r10_E1G", "AC240", 4, 0.5, flat(E=1e9, rough=1.0e-9), LADDER, 8, "up", "modulus (vs S03)"),
        ("S06_flat_r10_corr3", "AC240", 4, 0.5, flat(rough=1.0e-9, corr=3e-9), LADDER, 8, "down",
         "roughness correlation length (vs S03)"),
        ("S07_lam30_r14", "AC240", 4, 0.5, {"profile": "lamellar", "depth": 30e-9, "E_sample": 2e10,
                                             "roughness_rms": 1.4e-9}, LADDER, 8, "up", "rough lamellar (c01-like)"),
        ("S08_sin10_r10", "AC240", 4, 0.5, {"profile": "sinusoidal", "depth": 10e-9, "E_sample": 1e10,
                                             "roughness_rms": 1.0e-9}, LADDER, 8, "down", "sinusoidal"),
        ("S09_stiffsoft", "AC240", 4, 0.5, {"profile": "stiff/soft"}, LADDER, 8, "up", "mixed stiffness, default"),
        ("S10_blazed_r08", "AC240", 4, 0.5, {"profile": "blazed", "depth": 20e-9, "E_sample": 6e9,
                                              "roughness_rms": 0.8e-9}, LADDER, 8, "down", "blazed"),
    ],
    "op": [     # operating-point exploration (flat, rough 0.5 nm and 1 nm), 3 lines per radius
        ("O01_AC160_A1.0", "AC160", 1.0, 0.5, flat(rough=0.5e-9), LADDER, 3, "up", "AC160 amplitude"),
        ("O02_AC160_A1.5", "AC160", 1.5, 0.5, flat(rough=0.5e-9), LADDER, 3, "up", "AC160 amplitude"),
        ("O03_AC160_A2.5", "AC160", 2.5, 0.5, flat(rough=0.5e-9), LADDER, 3, "up", "AC160 amplitude"),
        ("O04_AC240_A2_r10", "AC240", 2, 0.5, flat(rough=1.0e-9), LADDER, 4, "up", "AC240 smaller amplitude, rough"),
        ("O05_AC240_A2_r0", "AC240", 2, 0.5, flat(rough=0.0), LADDER, 4, "up", "AC240 smaller amplitude, smooth"),
        ("O06_AC240_A4_r07_r10", "AC240", 4, 0.7, flat(rough=1.0e-9), LADDER, 4, "up", "AC240 setpoint 0.7, rough"),
        ("O07_AC240_A30_lam30_r14", "AC240", 30, 0.5, {"profile": "lamellar", "depth": 30e-9, "E_sample": 2e10,
                                                    "roughness_rms": 1.4e-9}, LADDER, 4, "down",
         "second condition for large tips (no bistability seen at A0 30 nm)"),
        ("O08_AC240_A30_flat_r10", "AC240", 30, 0.5, flat(rough=1.0e-9), LADDER, 4, "up", "second condition, flat"),
    ],
    "long": [   # prefix study: many lines at two large radii on a rough sample (bistability)
        ("L01_lam30_r14_R80", "AC240", 4, 0.5, {"profile": "lamellar", "depth": 30e-9, "E_sample": 2e10,
                                                 "roughness_rms": 1.4e-9}, [80, 100], 32, "up", "line-count prefixes"),
    ],
    "cal2": [   # AC240 at A0 2 nm, small radii only: candidate small-tip refinement condition (adds to O04/O05)
        ("Q01_A2_lam30_r14", "AC240", 2, 0.5, {"profile": "lamellar", "depth": 30e-9, "E_sample": 2e10,
                                              "roughness_rms": 1.4e-9}, [2, 3, 5, 8, 12, 20, 30], 5, "up", "A2 rough lamellar"),
        ("Q02_A2_stiffsoft", "AC240", 2, 0.5, {"profile": "stiff/soft"}, [2, 3, 5, 8, 12, 20, 30], 5, "down", "A2 mixed stiffness"),
        ("Q03_A2_flat_r20", "AC240", 2, 0.5, flat(rough=2.0e-9), [2, 3, 5, 8, 12, 20, 30], 5, "up", "A2 roughest flat"),
        ("Q04_A2_blazed_r08", "AC240", 2, 0.5, {"profile": "blazed", "depth": 20e-9, "E_sample": 6e9,
                                               "roughness_rms": 0.8e-9}, [2, 3, 5, 8, 12, 20, 30], 5, "down", "A2 blazed"),
        ("Q05_A2_sin10_r10", "AC240", 2, 0.5, {"profile": "sinusoidal", "depth": 10e-9, "roughness_rms": 1.0e-9},
         [2, 3, 5, 8, 12, 20, 30], 5, "up", "A2 sinusoidal"),
    ],
    "cal160": [  # AC160 at its own operating point (A0 1 nm: chosen from the "op" set for small-tip sensitivity)
        ("P01_AC160_flat_r0", "AC160", 1.0, 0.5, flat(rough=0.0), LADDER, 6, "up", "AC160 smooth"),
        ("P02_AC160_flat_r10", "AC160", 1.0, 0.5, flat(rough=1.0e-9), LADDER, 6, "down", "AC160 rough"),
        ("P03_AC160_lam30_r14", "AC160", 1.0, 0.5, {"profile": "lamellar", "depth": 30e-9, "E_sample": 2e10,
                                                     "roughness_rms": 1.4e-9}, LADDER, 6, "up", "AC160 rough lamellar"),
        ("P04_AC160_stiffsoft", "AC160", 1.0, 0.5, {"profile": "stiff/soft"}, LADDER, 6, "down", "AC160 mixed stiffness"),
    ],
    "ident": [  # identifiability: the same tip with a different Hamaker constant / half-angle
        ("I01_flat_H1e-19", "AC240", 4, 0.5, {**flat(rough=0.5e-9), "hamaker": 1e-19}, LADDER, 4, "up",
         "Hamaker constant halved"),
        ("I02_flat_half10", "AC240", 4, 0.5, {**flat(rough=0.5e-9), "half_angle": 10.0}, LADDER, 4, "up",
         "tip half-angle 10 deg"),
        ("I03_flat_half35", "AC240", 4, 0.5, {**flat(rough=0.5e-9), "half_angle": 35.0}, LADDER, 4, "up",
         "tip half-angle 35 deg"),
    ],
}


def plan(setn):
    return [dict(id=s[0], probe=s[1], A0=s[2] * NM, r=s[3], params=s[4], radii=[round(x * NM, 12) for x in s[5]],
                 per=s[6], order=s[7], purpose=s[8]) for s in SETS[setn]]


def minutes(c):
    return (len(c["radii"]) * c["per"] * 2.6 + 70) / 60


def run_cal(t, c, log=print):
    from afmac import core
    radii = c["radii"] if c["order"] == "up" else c["radii"][::-1]
    t._call("POST", "/api/settings/reset", {"part": "params"})
    t.put_settings(params={"probe": c["probe"]})
    t.put_settings(params={**c["params"], "tip_radius": radii[0]})
    inst = core.prepare_ac(t, log=lambda *a: None)
    n = len(radii) * c["per"]
    scan = {**core.summary(t)["settings"]["scan"], **SCAN, "lines": n, **inst.scan_for(c["A0"], c["r"]), "gain": 10.0}
    t0 = time.time()
    rid = t.start_image(scan, hold=True)
    lines = []
    for d in t.lines(rid, channels=CH):
        i = d["number"]
        lines.append({"number": i, "block": i // c["per"], "in_block": i % c["per"],
                      "data": {ch: {k: np.round(np.asarray(v, float) * (1e9 if ch != "Phase" else 1), 5).tolist()
                                    for k, v in d["data"][ch].items()} for ch in CH if ch in d["data"]}})
        if i >= n - 1:
            break
        j = i + 1
        t._call("POST", f"/api/runs/{rid}/next",
                {"scan": {}, "params": {"tip_radius": radii[j // c["per"]]} if j % c["per"] == 0 else {}})
    t.wait(rid)
    return {"id": c["id"], "run": rid, "probe": c["probe"], "purpose": c["purpose"],
            "units": "Height, Amplitude in nm; MinForce, MaxForce in nN; Phase in deg",
            "operating_point": {"A0": c["A0"], "r": c["r"], "gain": 10.0},
            "scan": {k: scan[k] for k in ("points", "lines", "scan_size", "scan_rate", "drive_amp", "setpoint_ac")},
            "instrument": {"k": inst.k, "f0": inst.f0, "q": inst.q, "amp_invols": inst.amp_invols,
                           "m_per_drive_volt": inst.m_per_drive_volt},
            "lines_per_block": c["per"], "lines": lines, "scan_seconds_wall": time.time() - t0,
            # ---- labels: used only by calibration fitting and scoring, never by inference ----
            "labels": {"block_radius": radii, "order": c["order"], "sample_params": c["params"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    ap.add_argument("--only", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    d = OUT / a.set
    d.mkdir(parents=True, exist_ok=True)
    todo = [c for c in plan(a.set) if (not a.only or c["id"].split("_")[0] in a.only.split(","))
            and not (d / f"{c['id']}.json").exists()]
    print(f"{a.set}: {len(todo)} samples, about {sum(minutes(c) for c in todo):.0f} min of twin time", flush=True)
    for c in todo:
        print(f"  {c['id']:28s} {c['probe']} A0 {c['A0']/NM:g} nm r {c['r']}  {len(c['radii'])} radii x {c['per']} lines"
              f"  ({c['purpose']})", flush=True)
    if a.dry_run:
        return
    from afmac.client import SmartAFM
    import c2x_benchmark as c2
    t = SmartAFM()
    for c in todo:
        if not c2.wait_idle(t):
            print("twin busy; stopping", flush=True)
            return
        t0 = time.time()
        try:
            res = run_cal(t, c)
            (d / f"{c['id']}.json").write_text(json.dumps(res))
            mf = {}
            for L in res["lines"]:
                if L["in_block"] > 0:
                    v = np.concatenate([L["data"]["MinForce"]["Trace"], L["data"]["MinForce"]["Retrace"]])
                    mf.setdefault(res["labels"]["block_radius"][L["block"]], []).append(float(np.nanmedian(v)))
            print(f"=== {c['id']}  {time.time()-t0:.0f} s  " + " ".join(
                f"{R/NM:g}:{np.median(v):.2f}" for R, v in sorted(mf.items())), flush=True)
        except Exception:  # noqa: BLE001
            (d / f"{c['id']}.error.txt").write_text(traceback.format_exc())
            print(f"=== {c['id']} FAILED: {traceback.format_exc().splitlines()[-1]}", flush=True)
            time.sleep(30)


if __name__ == "__main__":
    main()
