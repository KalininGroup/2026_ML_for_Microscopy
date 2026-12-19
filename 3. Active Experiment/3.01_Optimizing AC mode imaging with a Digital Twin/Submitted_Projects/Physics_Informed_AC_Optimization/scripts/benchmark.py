"""Benchmark the five algorithms on randomized samples, as the evaluator will.

Each condition: one of the twin's sample types with a random step height, modulus and
roughness, and a random tip radius. Per condition: the twin-defaults image (baseline), then
C1 (force limit), C2, C3, C4, C5. Every result is saved in results/bench/<cond>_<run>.json,
and a run that is already saved is skipped, so the benchmark can be stopped and resumed.

  python scripts/benchmark.py [--n 8] [--only c1,c5] [--summary]
"""
import argparse, json, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from afmac.client import SmartAFM
from afmac import core, challenges as ch, tipest

OUT = Path(__file__).resolve().parents[1] / "results" / "bench"
SCAN = {"points": 128, "lines": 32, "scan_size": 1e-6, "scan_rate": 1.0, "aspect": "1:1", "scan_angle": 0.0}
PROFILES = ["stiff/soft", "lamellar", "sinusoidal", "blazed", "flat", "lamellar"]
F_LIMITS = [1e-9, 3e-9, 10e-9]


def conditions(n, seed=2026):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        prof = PROFILES[i % len(PROFILES)]
        p = {"profile": prof,
             "depth": float(np.round(np.exp(rng.uniform(np.log(3e-9), np.log(60e-9))), 11)),
             "roughness_rms": float(np.round(rng.uniform(0.1e-9, 1.5e-9), 12)),
             "tip_radius": float(np.round(np.exp(rng.uniform(np.log(4e-9), np.log(60e-9))), 11))}
        E = float(np.exp(rng.uniform(np.log(0.5e9), np.log(150e9))))
        if prof == "stiff/soft":
            p["E_high"] = float(np.round(E, -6))
            p["E_low"] = float(np.round(E * rng.uniform(0.03, 0.3), -5))
        else:
            p["E_sample"] = float(np.round(E, -6))
        out.append(dict(name=f"c{i:02d}_{prof.replace('/', '')}", params=p,
                        f_limit=F_LIMITS[i % len(F_LIMITS)]))
    return out


def setup(twin, cond):
    twin._call("POST", "/api/settings/reset", {"part": "params"})
    twin.put_settings(params={"probe": "AC240"})
    twin.put_settings(params=cond["params"], scan={**SCAN, "mode": "AC Mode"})


def run_one(twin, cond, which):
    setup(twin, cond)
    if which == "default":
        res = ch.twin_defaults_image(twin)
    elif which == "c1":
        res = ch.best_image_under_force(twin, cond["f_limit"])
    elif which == "c2":
        res = ch.lowest_force_repulsive(twin)
    elif which == "c3":
        res = ch.fastest_attractive(twin)
    elif which == "c4":
        res = ch.self_tuning_feedback(twin)
    elif which == "c5":
        res = tipest.estimate_tip(twin)
        res["true_radius"] = cond["params"]["tip_radius"]
        res.pop("result", None)
        return res
    res["score"] = core.image_score(res, force_limit=cond["f_limit"] if which in ("c1", "default") else None)
    return res


def summary():
    rows = []
    for f in sorted(OUT.glob("*.json")):
        r = json.loads(f.read_text())
        cond, which = f.stem.rsplit("_", 1)
        s = r.get("score", {})
        rows.append(dict(cond=cond, which=which, **{k: s.get(k) for k in (
            "fmax_nN", "feedback_err_nm", "topo_err_nm", "trace_retrace_nm", "phase_att_frac",
            "phase_rep_frac", "scan_seconds", "force_ok")},
            rate=r.get("final_rate"), seconds=r.get("total_seconds"),
            R_est=r.get("radius"), R_true=r.get("true_radius"), f_limit=r.get("f_max")))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--only", default="default,c1,c2,c3,c4,c5")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--first", default="", help="condition indices to run first, e.g. 1,3")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.summary:
        for r in summary():
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if v is not None})
        raise SystemExit
    twin = SmartAFM()
    conds = conditions(a.n)
    first = [int(i) for i in a.first.split(",") if i]
    order = first + [i for i in range(len(conds)) if i not in first]
    (OUT / "conditions.json").write_text(json.dumps(conds, indent=1))
    for cond in [conds[i] for i in order]:
        for which in a.only.split(","):
            f = OUT / f"{cond['name']}_{which}.json"
            if f.exists():
                continue
            t0 = time.time()
            print(f"== {cond['name']} {which}  {cond['params']}", flush=True)
            try:
                res = run_one(twin, cond, which)
                res["condition"] = cond
                core.save(res, f)
                s = res.get("score") or {k: res.get(k) for k in ("radius", "true_radius", "minforce")}
                print(f"   done in {time.time()-t0:.0f} s: " +
                      ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()
                                if k in ("fmax_nN", "feedback_err_nm", "phase_att_frac", "phase_rep_frac",
                                         "scan_seconds", "force_ok", "radius", "true_radius")), flush=True)
            except Exception:
                traceback.print_exc()
                print(f"   FAILED {cond['name']} {which}", flush=True)
