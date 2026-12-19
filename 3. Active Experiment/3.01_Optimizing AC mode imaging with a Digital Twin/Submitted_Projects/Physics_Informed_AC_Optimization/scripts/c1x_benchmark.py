"""Resumable live benchmark of the Challenge-1 algorithms A (original), B (deterministic) and
C (Bayesian) on the digital twin. Every run is saved as results/c1x/<set>/<cond>_<algo>.json
and an existing file is never overwritten, so the script can be stopped and resumed.

Sets
  dev     the 8 conditions of scripts/benchmark.py (seed 2026). The original default and A
          runs already exist in results/bench and are used as they are; only B and C run.
  val     12 space-filling conditions (Latin hypercube, seed 4242): profile, step height,
          modulus, roughness, tip radius, scan rate 0.5-2 Hz, AC240 or AC160, cap 1/3/10 nN;
          default, A, B and C on each.
  blind   6 conditions drawn from seed 777 when first run, after B and C are frozen; A, B, C.
  repeat  A, B and C again on the dev conditions where A broke the cap in tuning (03, 05,
          07), as <cond>_<algo>_r<k>.json.
  postfix B and C on the two infeasible conditions (val v07, blind b03) with the runner
          that declines to image when the cap is infeasible (added after the blind set).

  py -3.14 scripts/c1x_benchmark.py --set dev [--algos B,C] [--only c01] [--dry-run]
  py -3.14 scripts/c1x_benchmark.py --summary

Truth is requested in the final image of every run only so the evaluation can score it;
no algorithm reads it (tests/test_c1x.py checks the package source).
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

OUT = ROOT / "results" / "c1x"
NM, NN = 1e-9, 1e-9
SECONDS = dict(default=100, A=210, B=200, C=215)       # per run, from A's benchmark + estimates
PROFILES = ["stiff/soft", "lamellar", "sinusoidal", "blazed", "flat"]
CAPS = [1e-9, 3e-9, 10e-9]


def _lhs(n, d, rng):
    u = (np.argsort(rng.random((d, n)), axis=1).T + rng.random((n, d))) / n
    return u


def space_filling(n, seed, prefix):
    rng = np.random.default_rng(seed)
    u = _lhs(n, 7, rng)
    out = []
    for i in range(n):
        prof = PROFILES[int(u[i, 0] * len(PROFILES))]
        logu = lambda x, lo, hi: float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))))
        p = {"profile": prof,
             "depth": float(np.round(logu(u[i, 1], 3e-9, 60e-9), 11)),
             "roughness_rms": float(np.round(0.1e-9 + u[i, 2] * 1.4e-9, 12)),
             "tip_radius": float(np.round(logu(u[i, 3], 4e-9, 60e-9), 11))}
        E = logu(u[i, 4], 0.5e9, 150e9)
        if prof == "stiff/soft":
            p["E_high"] = float(np.round(E, -6))
            p["E_low"] = float(np.round(E * (0.03 + 0.27 * rng.random()), -5))
        else:
            p["E_sample"] = float(np.round(E, -6))
        rate = [0.5, 1.0, 2.0][int(u[i, 5] * 3)]
        probe = "AC160" if i % 4 == 3 else "AC240"
        out.append(dict(name=f"{prefix}{i:02d}_{prof.replace('/', '')}", params=p, probe=probe,
                        scan_rate=rate, f_limit=CAPS[int(u[i, 6] * 3)]))
    return out


def conditions(which):
    import benchmark as bm
    if which in ("dev", "repeat"):
        conds = [dict(c, probe="AC240", scan_rate=1.0) for c in bm.conditions(8)]
        return conds if which == "dev" else [c for c in conds if c["name"][:3] in ("c03", "c05", "c07")]
    if which == "val":
        return space_filling(12, 4242, "v")
    if which == "blind":
        return space_filling(6, 777, "b")
    if which == "postfix":
        return ([c for c in space_filling(12, 4242, "v") if c["name"].startswith("v07")]
                + [c for c in space_filling(6, 777, "b") if c["name"].startswith("b03")])
    raise ValueError(which)


def default_algos(which):
    return {"dev": ["B", "C"], "val": ["default", "A", "B", "C"], "blind": ["A", "B", "C"],
            "repeat": ["A", "B", "C"], "postfix": ["B", "C"]}[which]


def setup(twin, cond):
    import benchmark as bm
    twin._call("POST", "/api/settings/reset", {"part": "params"})
    twin.put_settings(params={"probe": cond["probe"]})
    twin.put_settings(params=cond["params"],
                      scan={**bm.SCAN, "scan_rate": cond["scan_rate"], "mode": "AC Mode"})


def run_one(twin, cond, algo):
    from afmac import challenges as ch, core
    from afmac.c1x import runner
    setup(twin, cond)
    if algo == "default":
        res = ch.twin_defaults_image(twin)
    else:
        res = runner.run(twin, cond["f_limit"], algo=algo, score_channels=True)
    res["score"] = None if res.get("declined") else core.image_score(res, force_limit=cond["f_limit"])
    res["condition"] = cond
    return res


def planned(which, algos, only, repeats=2):
    out = []
    for c in conditions(which):
        if only and not any(c["name"].startswith(o) for o in only):
            continue
        for a in algos:
            if which == "repeat":
                out += [(c, a, OUT / which / f"{c['name']}_{a}_r{k}.json") for k in range(1, repeats + 1)]
            else:
                out.append((c, a, OUT / which / f"{c['name']}_{a}.json"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["dev", "val", "blind", "repeat", "postfix"])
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
        print(f"  {p.name:34s} cap {c['f_limit']/NN:g} nN  {c['probe']} {c['scan_rate']} Hz  {c['params']['profile']}")
    if a.dry_run or not todo:
        return
    from afmac import core
    from afmac.client import SmartAFM
    twin = SmartAFM()
    (OUT / a.set).mkdir(parents=True, exist_ok=True)
    for c, al, p in todo:
        if p.exists():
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
        s, led = res["score"], res.get("ledger", {})
        if s is None:
            print(f"    declined: no final image (cap infeasible)  tuning peak "
                  f"{led.get('tuning', {}).get('fmax_nN', float('nan')):.2f} nN  {time.time()-t0:.0f} s", flush=True)
            continue
        print(f"    feedback {s['feedback_err_nm']:.2f} nm  final peak {s['fmax_nN']:.2f} nN  "
              f"tuning peak {led.get('tuning', {}).get('fmax_nN', float('nan')):.2f} nN  "
              f"{time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
