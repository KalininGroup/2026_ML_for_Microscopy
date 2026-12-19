"""Resumable live benchmark of the Challenge-2 algorithms A (original), B (boundary search)
and C (hybrid GP) on the digital twin.  Every run is saved as
results/c2x/<set>/<cond>_<algo>[_r<k>].json and an existing file is never overwritten.

Sets
  physics  two maps (AC240 and AC160) on one anchor sample: at 3 free amplitudes, r swept
           down 0.9 -> 0.1 and back up in 0.1 steps (attractive/repulsive boundary and
           hysteresis), 1 line per point; then B on the anchor and on 6 matched variants that
           each change one property (soft, hard, rough, sharp tip, blunt tip, AC160).
  dev      the 8 conditions of scripts/benchmark.py (seed 2026). A's runs already exist in
           results/bench/<cond>_c2.json and are used as they are; only B and C run.
  val      8 hand-stratified conditions covering soft, hard, mixed stiffness, flat,
           lamellar, blazed, sinusoidal, tall and shallow, low and high roughness, sharp and
           blunt tips, AC240 and AC160; A, B, C.
  blind    4 conditions drawn from seed 31337 (same ranges as scripts/benchmark.py); A, B, C.
  repeat   c00, c02, c06 (A's stiff/soft and transient cases) once more; A, B, C.
  followup B2 (B with the "growth" oscillation rule, added after the flat-sample finding) on the
           three conditions where the rule changed B's decisions: dev c04, val v03, blind b02.
           Not blind for B2 (the fix was made after seeing them).
  blind2   a fresh blind set for B2, drawn after B2 was frozen: one condition per entry of benchmark.PROFILES (6,
           lamellar twice), other parameters from seed 777 with the ranges of scripts/benchmark.py, last one AC160;
           A and B2.

  py -3.14 scripts/c2x_benchmark.py --set dev [--algos B,C] [--only c01] [--dry-run]

Truth/NormMean are requested in final images only so the evaluation can score them; no
algorithm reads them (tests/test_c2x.py checks the package source).
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

OUT = ROOT / "results" / "c2x"
NM = 1e-9
SECONDS = dict(A=230, B=280, B2=280, C=290, map=200)
ANCHOR = {"profile": "lamellar", "depth": 12e-9, "E_sample": 10e9, "roughness_rms": 0.5e-9, "tip_radius": 15e-9}


def _c(name, params, probe="AC240", rate=1.0):
    return dict(name=name, params=params, probe=probe, scan_rate=rate)


def conditions(which):
    import benchmark as bm
    if which in ("dev", "repeat"):
        conds = [dict(c, probe="AC240", scan_rate=1.0) for c in bm.conditions(8)]
        return conds if which == "dev" else [c for c in conds if c["name"][:3] in ("c00", "c02", "c06")]
    if which == "physics":
        return [_c("p0_anchor", ANCHOR), _c("p1_soft", {**ANCHOR, "E_sample": 1e9}),
                _c("p2_hard", {**ANCHOR, "E_sample": 100e9}), _c("p3_rough", {**ANCHOR, "roughness_rms": 1.5e-9}),
                _c("p4_sharp", {**ANCHOR, "tip_radius": 5e-9}), _c("p5_blunt", {**ANCHOR, "tip_radius": 40e-9}),
                _c("p6_ac160", ANCHOR, probe="AC160")]
    if which == "val":
        return [
            _c("v00_lamellar_soft", {"profile": "lamellar", "depth": 20e-9, "E_sample": 1e9, "roughness_rms": 0.5e-9, "tip_radius": 10e-9}),
            _c("v01_blazed_hard_tall_blunt", {"profile": "blazed", "depth": 40e-9, "E_sample": 100e9, "roughness_rms": 0.3e-9, "tip_radius": 30e-9}),
            _c("v02_stiffsoft_rough", {"profile": "stiff/soft", "depth": 6e-9, "E_high": 50e9, "E_low": 1e9, "roughness_rms": 1.2e-9, "tip_radius": 8e-9}),
            _c("v03_flat_sharp_ac160", {"profile": "flat", "depth": 5e-9, "E_sample": 5e9, "roughness_rms": 0.2e-9, "tip_radius": 5e-9}, probe="AC160"),
            _c("v04_sinusoidal_shallow_blunt", {"profile": "sinusoidal", "depth": 4e-9, "E_sample": 20e9, "roughness_rms": 1.0e-9, "tip_radius": 50e-9}),
            _c("v05_lamellar_tall_ac160", {"profile": "lamellar", "depth": 60e-9, "E_sample": 70e9, "roughness_rms": 0.8e-9, "tip_radius": 15e-9}, probe="AC160"),
            _c("v06_stiffsoft_verysoft", {"profile": "stiff/soft", "depth": 15e-9, "E_high": 10e9, "E_low": 0.3e9, "roughness_rms": 0.4e-9, "tip_radius": 20e-9}),
            _c("v07_blazed_soft_rough_sharp", {"profile": "blazed", "depth": 10e-9, "E_sample": 2e9, "roughness_rms": 1.5e-9, "tip_radius": 6e-9}),
        ]
    if which == "followup":
        return [c for w, pre in (("dev", "c04"), ("val", "v03"), ("blind", "b02")) for c in conditions(w)
                if c["name"].startswith(pre)]
    if which == "blind2":
        rng = np.random.default_rng(777)
        out = []
        for i, prof in enumerate(bm.PROFILES):
            p = {"profile": prof, "depth": float(np.round(np.exp(rng.uniform(np.log(3e-9), np.log(60e-9))), 11)),
                 "roughness_rms": float(np.round(rng.uniform(0.1e-9, 1.5e-9), 12)),
                 "tip_radius": float(np.round(np.exp(rng.uniform(np.log(4e-9), np.log(60e-9))), 11))}
            E = float(np.exp(rng.uniform(np.log(0.5e9), np.log(150e9))))
            if prof == "stiff/soft":
                p.update(E_high=float(np.round(E, -6)), E_low=float(np.round(E * rng.uniform(0.03, 0.3), -5)))
            else:
                p["E_sample"] = float(np.round(E, -6))
            out.append(_c(f"n{i:02d}_{prof.replace('/', '')}", p,
                          probe="AC160" if i == len(bm.PROFILES) - 1 else "AC240"))
        return out
    if which == "blind":
        rng = np.random.default_rng(31337)
        out = []
        for i in range(4):
            prof = bm.PROFILES[int(rng.integers(5))]
            p = {"profile": prof, "depth": float(np.round(np.exp(rng.uniform(np.log(3e-9), np.log(60e-9))), 11)),
                 "roughness_rms": float(np.round(rng.uniform(0.1e-9, 1.5e-9), 12)),
                 "tip_radius": float(np.round(np.exp(rng.uniform(np.log(4e-9), np.log(60e-9))), 11))}
            E = float(np.exp(rng.uniform(np.log(0.5e9), np.log(150e9))))
            if prof == "stiff/soft":
                p.update(E_high=float(np.round(E, -6)), E_low=float(np.round(E * rng.uniform(0.03, 0.3), -5)))
            else:
                p["E_sample"] = float(np.round(E, -6))
            out.append(_c(f"b{i:02d}_{prof.replace('/', '')}", p, probe="AC160" if i == 3 else "AC240"))
        return out
    raise ValueError(which)


def default_algos(which):
    return {"physics": ["map", "B"], "dev": ["B", "C"], "val": ["A", "B", "C"], "blind": ["A", "B", "C"],
            "repeat": ["A", "B", "C"], "followup": ["B2"], "blind2": ["A", "B2"]}[which]


def setup(twin, cond):
    import benchmark as bm
    twin._call("POST", "/api/settings/reset", {"part": "params"})
    twin.put_settings(params={"probe": cond["probe"]})
    twin.put_settings(params=cond["params"], scan={**bm.SCAN, "scan_rate": cond["scan_rate"], "mode": "AC Mode"})


def hysteresis_map(twin, log=print):
    """At 3 free amplitudes (scaled 1/sqrt(k) from 40/55/75 nm on AC240), r down 0.9 -> 0.1
    and back up, one line per point, in one held tuning image per amplitude."""
    import math
    from afmac import challenges as ch, core, engine
    from afmac.c2x import drive
    scan = ch._present_scan(twin, None)
    inst = core.prepare_ac(twin, log=log)
    s = math.sqrt(3.43 / inst.k)
    amps = [a * NM * s for a in (40, 55, 75)]
    rs = [round(0.9 - 0.1 * i, 2) for i in range(9)]
    seq = [(a, r) for a in amps for r in rs + rs[::-1][1:]]

    def proc(ctx):
        yield ctx.set(A0=amps[0], r=0.95, gain=10.0)
        for a, r in seq:
            yield ctx.set(A0=a, r=r, gain=10.0)
        yield ctx.set()
        return dict(sequence=seq)
    ctx = engine.Ctx(inst, scan, log)
    info, runs = drive.run_procedure(twin, ctx, proc, log=log)
    return dict(kind="hysteresis_map", instrument=inst, amplitudes=amps, sequence=seq, tuning_runs=runs,
                tuning_lines=ctx.lines)


def run_one(twin, cond, algo):
    from afmac import core
    from afmac.c2x import runner
    setup(twin, cond)
    if algo == "map":
        res = hysteresis_map(twin)
    else:
        res = runner.run(twin, algo=algo, score_channels=True)
        res["score"] = core.image_score(res)
    res["condition"] = cond
    return res


def planned(which, algos, only, repeats=1):
    out = []
    for c in conditions(which):
        if only and not any(c["name"].startswith(o) for o in only):
            continue
        for a in algos:
            if which == "physics" and a == "map" and c["name"] not in ("p0_anchor", "p6_ac160"):
                continue
            if which == "repeat":
                out += [(c, a, OUT / which / f"{c['name']}_{a}_r{k}.json") for k in range(1, repeats + 1)]
            else:
                out.append((c, a, OUT / which / f"{c['name']}_{a}.json"))
    return out


def wait_idle(twin, limit=300.0):
    """True once the account has no queued or running simulation (waits up to ``limit`` s).
    Never stops a run: one left running may belong to another client of the account."""
    t0 = time.time()
    while time.time() - t0 < limit:
        if not [r for r in twin.runs() if r.get("status") not in ("done", "stopped")]:
            return True
        time.sleep(10)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["physics", "dev", "val", "blind", "repeat", "followup", "blind2"])
    ap.add_argument("--algos", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    algos = a.algos.split(",") if a.algos else default_algos(a.set)
    only = a.only.split(",") if a.only else None
    todo = [(c, al, p) for c, al, p in planned(a.set, algos, only) if not p.exists()]
    est = sum(SECONDS[al] for _, al, _ in todo)
    print(f"{a.set}: {len(todo)} runs to do, about {est/60:.0f} min of twin time")
    for c, al, p in todo:
        print(f"  {p.name:40s} {c['probe']} {c['scan_rate']} Hz  {c['params']['profile']}")
    if a.dry_run or not todo:
        return
    from afmac import core
    from afmac.client import SmartAFM
    twin = SmartAFM()
    (OUT / a.set).mkdir(parents=True, exist_ok=True)
    for c, al, p in todo:
        if p.exists():
            continue
        if not wait_idle(twin):
            print(f"=== {p.name}: skipped, the twin is busy with a run this script did not start", flush=True)
            continue
        t0 = time.time()
        print(f"=== {p.name}", flush=True)
        try:
            res = run_one(twin, c, al)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            (OUT / a.set / f"{p.stem}.error.txt").write_text(traceback.format_exc(), encoding="utf8")
            continue
        core.save(res, p)
        cv = res.get("coverage")
        if cv:
            print(f"    repulsive {100*cv['rep_frac']:.3f} % ({cv['nonrep']} readings, {cv['lines_affected']} lines)  "
                  f"peak {cv['fmax_nN']:.1f} nN  f99 {cv['f99_nN']:.1f}  median {cv['fmed_nN']:.1f}  "
                  f"feedback {res['score']['feedback_err_nm']:.2f} nm  {time.time()-t0:.0f} s", flush=True)
        else:
            print(f"    saved ({time.time()-t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
