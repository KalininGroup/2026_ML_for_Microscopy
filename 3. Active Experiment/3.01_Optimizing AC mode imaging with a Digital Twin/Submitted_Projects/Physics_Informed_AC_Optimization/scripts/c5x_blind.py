"""Challenge 5 validation / blind harness.

The HARNESS (this file) mounts a labelled condition (sample + tip) through the benchmark
setup; the ESTIMATOR (afmac.c5x.estimate.estimate_tip, frozen model) then runs exactly as on
an unknown sample, without labels. Labels are attached to the saved result afterwards, in a
separate "labels" block, for scoring.

  py -3.14 scripts/c5x_blind.py --set blind  [--dry-run]     (seed recorded below)
  py -3.14 scripts/c5x_blind.py --set same    (one tip, several surfaces)
  py -3.14 scripts/c5x_blind.py --score       -> results/c5x/blind/summary.md

Sets:
  blind  14 conditions, seed 5151, drawn after the model was frozen: profile from
         {flat, lamellar, sinusoidal, blazed, stiff/soft}, roughness 0-2 nm, depth 3-60 nm,
         modulus 0.5-150 GPa, radius log-uniform 2.5-120 nm; AC240.
  same   two fixed tips (6 nm and 40 nm) each on 5 different surfaces (sample independence).
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "c5x" / "blind"
NM = 1e-9
SEED = 5151
PROFILES = ["flat", "lamellar", "sinusoidal", "blazed", "stiff/soft"]


def blind_conditions(n=14, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        prof = PROFILES[i % len(PROFILES)]
        p = {"profile": prof, "roughness_rms": float(np.round(rng.uniform(0.0, 2.0e-9), 12)),
             "tip_radius": float(np.round(np.exp(rng.uniform(np.log(2.5e-9), np.log(120e-9))), 11))}
        E = float(np.exp(rng.uniform(np.log(0.5e9), np.log(150e9))))
        if prof != "flat":
            p["depth"] = float(np.round(np.exp(rng.uniform(np.log(3e-9), np.log(60e-9))), 11))
        if prof == "stiff/soft":
            p["E_high"] = float(np.round(E, -6))
            p["E_low"] = float(np.round(E * rng.uniform(0.03, 0.3), -5))
        else:
            p["E_sample"] = float(np.round(E, -6))
        out.append(dict(name=f"b{i:02d}_{prof.replace('/', '')}", probe="AC240", params=p))
    return out


def blind160_conditions():
    """AC160 blind set (seed 5152, recorded; drawn after the AC160 operating point was chosen)."""
    out = []
    for c in blind_conditions(4, seed=5152):
        p = dict(c["params"])
        p["tip_radius"] = float(min(p["tip_radius"], 95e-9))
        out.append(dict(name=c["name"].replace("b", "a160_", 1), probe="AC160", params=p))
    return out


def same_conditions():
    surfaces = [("flat_smooth", {"profile": "flat", "E_sample": 7e10, "roughness_rms": 0.2e-9}),
                ("flat_rough", {"profile": "flat", "E_sample": 7e10, "roughness_rms": 1.5e-9}),
                ("lam_soft", {"profile": "lamellar", "depth": 20e-9, "E_sample": 1e9, "roughness_rms": 0.8e-9}),
                ("sin_stiff", {"profile": "sinusoidal", "depth": 8e-9, "E_sample": 1e11, "roughness_rms": 0.5e-9}),
                ("stiffsoft", {"profile": "stiff/soft", "depth": 10e-9, "roughness_rms": 1.0e-9})]
    out = []
    for R in (6e-9, 40e-9):
        for s, p in surfaces:
            out.append(dict(name=f"same_R{R/NM:g}_{s}", probe="AC240", params={**p, "tip_radius": R}))
    return out


def setup(twin, cond):
    """Harness only: mount the labelled condition."""
    import benchmark as bm
    twin._call("POST", "/api/settings/reset", {"part": "params"})
    twin.put_settings(params={"probe": cond["probe"]})
    twin.put_settings(params=cond["params"], scan={**bm.SCAN, "mode": "AC Mode"})


def run(setn, dry):
    from afmac.client import SmartAFM
    import c2x_benchmark as c2
    from afmac.c5x import estimate
    conds = {"blind": blind_conditions, "same": same_conditions, "blind160": blind160_conditions}[setn]()
    d = OUT / setn
    d.mkdir(parents=True, exist_ok=True)
    todo = [c for c in conds if not (d / f"{c['name']}.json").exists()]
    print(f"{setn}: {len(todo)} conditions, about {2.3 * len(todo):.0f} min", flush=True)
    for c in todo:
        print("  ", c["name"], {k: v for k, v in c["params"].items()}, flush=True)
    if dry:
        return
    t = SmartAFM()
    for c in todo:
        if not c2.wait_idle(t):
            print("twin busy; stopping")
            return
        t0 = time.time()
        try:
            setup(t, c)
            res = estimate.estimate_tip(t, log=lambda *a: None)            # no labels passed
            res["labels"] = {"tip_radius_nm": c["params"]["tip_radius"] / NM, "params": c["params"], "probe": c["probe"]}
            (d / f"{c['name']}.json").write_text(json.dumps(res, default=float))
            print(f"=== {c['name']}: est {res['radius_nm']:.2f} nm  true {c['params']['tip_radius']/NM:.2f}  "
                  f"({100*(res['radius_nm']/(c['params']['tip_radius']/NM)-1):+.1f} %)  conf {res['conf']}  "
                  f"lines {res['measurement']['n_settled']}  {time.time()-t0:.0f} s  {'; '.join(res['flags'])}", flush=True)
        except Exception:  # noqa: BLE001
            (d / f"{c['name']}.error.txt").write_text(traceback.format_exc())
            print(f"=== {c['name']} FAILED {traceback.format_exc().splitlines()[-1]}", flush=True)
            time.sleep(20)


def score():
    """Score saved blind results (labels attached after inference). Also applies the original method A
    (deployed tipest table) to the very same measured features, for a paired comparison."""
    import csv
    import numpy as np
    from afmac.c5x import data, models
    A = {p: models.A().fit([r for r in data.legacy_tables() if r["probe"] == p]) for p in ("AC240", "AC160")}
    rows = []
    for setn in ("blind", "same", "blind160"):
        for f in sorted((OUT / setn).glob("*.json")):
            res = json.loads(f.read_text())
            R = res["labels"]["tip_radius_nm"]
            row = dict(set=setn, name=f.stem, probe=res["labels"]["probe"], R=R, est=res["radius_nm"],
                       lo=res["interval_nm"][0], hi=res["interval_nm"][1], conf=res["conf"],
                       first=res.get("first", {}).get("radius_nm", res["radius_nm"]),
                       stages="+".join(["main"] + (["A30"] if "second" in res else []) + (["A2"] if "small_tip" in res else [])),
                       profile=res["labels"]["params"].get("profile"), rough=res["labels"]["params"].get("roughness_rms", 5e-10) / NM,
                       hamaker=res["labels"]["params"].get("hamaker"), half_angle=res["labels"]["params"].get("half_angle"),
                       lines=res["measurement"]["n_settled"] + res.get("small_tip", {}).get("n_settled", 0),
                       seconds=res["seconds"], flags="; ".join(res["flags"]))
            if "features" in res and res["labels"]["probe"] == "AC240":    # A0 4 nm scan = A's own operating point
                rec = dict(probe=res["labels"]["probe"], A0_nm=4.0, r=0.5, agg=res["features"], raw_available=True,
                           sample="x", label={})
                pa = A[rec["probe"]].predict(rec)
                row.update(est_A=pa["R"], lo_A=pa["lo"], hi_A=pa["hi"])
            row["err"] = 100 * (row["est"] / R - 1)
            row["err_A"] = 100 * (row["est_A"] / R - 1) if "est_A" in row else np.nan
            row["covered"] = bool(row["lo"] <= R <= row["hi"])
            rows.append(row)
    if not rows:
        print("no results"); return
    with open(OUT / "blind_scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) + [k for k in ("est_A", "lo_A", "hi_A", "err_A")
                                                                   if k not in rows[0]], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    summ = {}
    for setn in sorted({r["set"] for r in rows}):
        rr = [r for r in rows if r["set"] == setn]
        e = np.abs([r["err"] for r in rr]); eA = np.abs([r["err_A"] for r in rr])
        Rv = np.array([r["R"] for r in rr]); sm = Rv < 10
        summ[setn] = dict(n=len(rr), MdAPE=float(np.median(e)), MAPE=float(np.mean(e)), worst=float(e.max()),
                          within10=float(np.mean(e <= 10)), coverage=float(np.mean([r["covered"] for r in rr])),
                          MdAPE_small=float(np.median(e[sm])) if sm.any() else None,
                          worst_small=float(e[sm].max()) if sm.any() else None,
                          **(dict(A_MdAPE=float(np.nanmedian(eA)), A_MAPE=float(np.nanmean(eA)), A_worst=float(np.nanmax(eA)),
                                  A_within10=float(np.mean(eA[np.isfinite(eA)] <= 10))) if np.isfinite(eA).any()
                             else dict(A_note="A not comparable: scan not at A's operating point")),
                          median_seconds=float(np.median([r["seconds"] for r in rr])))
        if setn == "same":
            for R0 in sorted({round(r["R"], 2) for r in rr}):
                ests = np.array([r["est"] for r in rr if abs(r["R"] - R0) < 0.01])
                summ[setn][f"R{R0:g}_across_surfaces"] = dict(mean=float(ests.mean()), cv_pct=float(100 * ests.std(ddof=1) / ests.mean()),
                                                               spread_pct=float(100 * (ests.max() - ests.min()) / R0))
    (OUT / "blind_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["blind", "same", "blind160"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.set:
        run(a.set, a.dry_run)
    if a.score:
        score()


if __name__ == "__main__":
    main()
