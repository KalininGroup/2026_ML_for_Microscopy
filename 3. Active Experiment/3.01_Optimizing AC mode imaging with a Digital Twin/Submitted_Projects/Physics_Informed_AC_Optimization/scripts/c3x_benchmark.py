"""Resumable live benchmark of the Challenge-3 algorithms A (original), B (physics boundary
search), C (GP rate search), D (B + adaptive line-rate supervisor) and the twin defaults.
Every run is saved as results/c3x/<set>/<cond>_<algo>[_r<k>].json; an existing file is never
overwritten and a failed run leaves <name>.error.txt (never skipped silently).

Sets (the sample is changed only here, in the benchmark setup, never by an algorithm)
  smoke   B on dev c01 (tall lamellar) and c02 (sinusoidal)
  dev     the 8 conditions of scripts/benchmark.py (seed 2026); A's and the defaults' runs
          already exist in results/bench/<cond>_c3.json / _default.json; B, C, D run here
  val     the 8 hand-stratified validation conditions of the C2 study (scripts/c2x_benchmark.py);
          A, B, C, D, default
  blind   one condition per entry of benchmark.PROFILES (6), parameters from seed 4242 with
          the ranges of scripts/benchmark.py, the last on AC160, drawn after B/C/D were frozen;
          A, B, C, D, default
  repeat  dev c01, c03, c07 once more; A, B, D
  fix     B3 (B with its benchmark fixes, afmac/c3x/algo_b3.py) on the conditions where B failed
          (val v02, v03, v05, v06; blind x05) and on dev c00, c02, c05, c07 as a regression check.
          Not blind for B3: these conditions motivated it.
  blind3  a fresh blind set for B3, drawn after B3 was frozen (seed 2718): one condition per
          entry of benchmark.PROFILES, the last two on AC160; A, B, B3, default.

B/C/D were revised once after the first dev pass (v2: force headroom for the final rate, one
gain cut on oscillation-only failures, attractive-spike slow-down once per frame); dev was
rerun with --tag _v2 and the first pass is kept.  val/blind/repeat ran with v2 only.

  py -3.14 scripts/c3x_benchmark.py --set dev [--algos B,C] [--only c01] [--dry-run]

Truth/NormMean are requested in final images only so the evaluation can score them; no
algorithm reads them (tests/test_c3x.py checks the package source).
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

OUT = ROOT / "results" / "c3x"
SECONDS = dict(A=170, B=130, B3=130, C=130, D=130, default=100)


def conditions(which):
    import benchmark as bm
    import c2x_benchmark as c2
    if which in ("dev", "smoke", "repeat"):
        conds = [dict(c, probe="AC240", scan_rate=1.0) for c in bm.conditions(8)]
        pick = {"dev": None, "smoke": ("c01", "c02"), "repeat": ("c01", "c03", "c07")}[which]
        return conds if pick is None else [c for c in conds if c["name"][:3] in pick]
    if which == "val":
        return c2.conditions("val")
    if which == "fix":
        pick = {"val": ("v02", "v03", "v05", "v06"), "blind": ("x05",), "dev": ("c00", "c02", "c05", "c07")}
        return [c for w, pre in pick.items() for c in conditions(w) if c["name"][:3] in pre]
    if which == "blind3":
        rng = np.random.default_rng(2718)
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
            out.append(dict(name=f"y{i:02d}_{prof.replace('/', '')}", params=p, scan_rate=1.0,
                            probe="AC160" if i >= len(bm.PROFILES) - 2 else "AC240"))
        return out
    if which == "blind":
        rng = np.random.default_rng(4242)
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
            out.append(dict(name=f"x{i:02d}_{prof.replace('/', '')}", params=p, scan_rate=1.0,
                            probe="AC160" if i == len(bm.PROFILES) - 1 else "AC240"))
        return out
    raise ValueError(which)


def default_algos(which):
    return {"smoke": ["B"], "dev": ["B", "C", "D"], "val": ["A", "B", "C", "D", "default"],
            "blind": ["A", "B", "C", "D", "default"], "repeat": ["A", "B", "D"], "fix": ["B3"],
            "blind3": ["A", "B", "B3", "default"]}[which]


def run_one(twin, cond, algo):
    import c2x_benchmark as c2
    from afmac import challenges as ch, core
    from afmac.c3x import features, runner
    c2.setup(twin, cond)
    if algo == "default":
        res = ch.twin_defaults_image(twin)
        res["image"] = features.image_features(res["lines"], None, None)
    else:
        res = runner.run(twin, algo=algo, score_channels=True)
    res["score"] = core.image_score(res)
    res["condition"] = cond
    return res


def planned(which, algos, only, tag=""):
    out = []
    for c in conditions(which):
        if only and not any(c["name"].startswith(o) for o in only):
            continue
        for a in algos:
            sfx = "_r2" if which == "repeat" else ""
            out.append((c, a, OUT / which / f"{c['name']}_{a}{sfx}{tag}.json"))
    return out


def main():
    import c2x_benchmark as c2
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["smoke", "dev", "val", "blind", "repeat", "fix", "blind3"])
    ap.add_argument("--algos", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tag", default="", help="file-name suffix for a rerun after a code change (e.g. _v2)")
    a = ap.parse_args()
    algos = a.algos.split(",") if a.algos else default_algos(a.set)
    only = a.only.split(",") if a.only else None
    todo = [(c, al, p) for c, al, p in planned(a.set, algos, only, a.tag) if not p.exists()]
    est = sum(SECONDS[al] for _, al, _ in todo)
    print(f"{a.set}: {len(todo)} runs to do, about {est/60:.0f} min of twin time")
    for c, al, p in todo:
        print(f"  {p.name:40s} {c['probe']}  {c['params']['profile']}")
    if a.dry_run or not todo:
        return
    from afmac import core
    from afmac.client import SmartAFM
    twin = SmartAFM()
    (OUT / a.set).mkdir(parents=True, exist_ok=True)
    for c, al, p in todo:
        if p.exists():
            continue
        if not c2.wait_idle(twin):
            print(f"=== {p.name}: skipped, the twin is busy with a run this script did not start", flush=True)
            (OUT / a.set / f"{p.stem}.error.txt").write_text("skipped: twin busy with another run\n", encoding="utf8")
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
        im, sc, t = res["image"], res["score"], res.get("time", {})
        print(f"    rate {res.get('final_rate', 1.0):.2f} Hz (eff {t.get('effective_rate') or 0:.2f})  "
              f"attractive {100*im['att_frac']:.3f} % ({im['nonatt']})  peak {im['fmax_nN']:.1f} nN  "
              f"f99 {im['f99_nN']:.2f}  topo {sc['topo_err_nm']:.2f} nm  tune {t.get('tuning_sim_s', 0):.1f} sim-s  "
              f"{time.time()-t0:.0f} s wall", flush=True)


if __name__ == "__main__":
    main()
