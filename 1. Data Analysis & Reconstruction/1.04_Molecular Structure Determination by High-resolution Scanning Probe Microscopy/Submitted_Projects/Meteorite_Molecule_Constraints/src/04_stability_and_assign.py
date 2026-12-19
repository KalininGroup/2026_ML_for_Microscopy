"""Two results on the real HR-AFM maps.

(a) NEGATIVE: the simulation-validated ring extractor does not transfer.
    We sweep the binarisation threshold over every constant-height frame of
    every molecule and record how far the extracted ring count moves. A
    stability gate (ring count must be constant over the central part of the
    sweep) is added so the pipeline refuses loudly instead of inventing a
    structure. The same gate is run on the plants, where it must pass.

(b) POSITIVE: the constraint engine, which the plants do validate, is run on
    skeletal features read by eye from the authors' own exports, with the
    reading uncertainty carried through as an interval.
"""
import os, sys, glob, json, csv
import numpy as np
from scipy.io import netcdf_file
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formula_db import load_combined_csv, load_dbe_table, formula_str, RES
from skeleton import (extract_skeleton, check_lattice_scale, hex_lattice_core,
                      render_df)
from constrain import shortlist

HERE = os.path.dirname(os.path.abspath(__file__))
NC = os.path.join(HERE, os.pardir, "data", "nc")
SWEEP = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]


def read_nc(p):
    f = netcdf_file(p, "r", mmap=False)
    img = np.array(f.variables["FloatField"].data).squeeze().astype(float)
    dx = float(np.array(f.variables["dx"].data))
    f.close()
    return img, 1.0 / dx


def prep(raw, px, hpA=2.5, locA=5.0):
    """High-pass at 2.5 A to remove the attractive well, then normalise by the
    local amplitude so that in-plane bond ridges and much brighter
    out-of-plane groups are on the same footing."""
    hp = raw - gaussian_filter(raw, sigma=hpA * px)
    hp = gaussian_filter(hp, sigma=0.5)
    s = np.sqrt(gaussian_filter(hp ** 2, sigma=locA * px))
    return hp / (s + 1e-9 * s.max())


def ring_sweep(img, px):
    out = []
    for fr in SWEEP:
        ft = extract_skeleton(img, px, frac=fr)
        out.append(ft.get("rings") if ft.get("ok") else None)
    return out


def stable(counts, need=2):
    """Stability gate: among the threshold steps that return a ring count at
    all, the modal value must hold over a contiguous run of at least `need`
    steps. need=2 is the level at which all five plants pass; we also report
    need=4 so the gate cannot be accused of being set to the plants."""
    vals = [c for c in counts if c is not None and c > 0]
    if not vals:
        return False, None, 0
    mode = max(set(vals), key=vals.count)
    run, best = 0, 0
    for c in counts:
        run = run + 1 if c == mode else 0
        best = max(best, run)
    return (best >= need), mode, best


def main():
    report = {"threshold_sweep": SWEEP}

    # --- gate must PASS on the plants (same code path, same sweep) ---------
    plants = [("benzene", [(0, 0)], 1), ("naphthalene", [(0, 0), (1, 0)], 2),
              ("anthracene", [(0, 0), (1, 0), (2, 0)], 3),
              ("pyrene", [(0, 0), (1, 0), (0, 1), (1, 1)], 4),
              ("coronene", [(0, 0), (1, 0), (-1, 0), (0, 1), (-1, 1),
                            (0, -1), (1, -1)], 7)]
    def realistic(at, bo, px, seed=3):
        """A plant dressed like a measured frame: wide empty substrate, a broad
        attractive well over the molecule, and substrate noise. This goes
        through prep() exactly as a measured frame does, so the comparison
        between plants and measured frames tests the same code path."""
        im = render_df(at, bo, px_per_A=px, pad=14.0, noise=0.0)
        h, w = im.shape
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = ((xx - w / 2.) ** 2 + (yy - h / 2.) ** 2) / (px ** 2)
        well = -3.0 * np.exp(-r2 / (2 * (0.30 * min(h, w) / px) ** 2))
        rg = np.random.default_rng(seed)
        return im + well + rg.normal(0, 0.05, im.shape)

    pl = []
    for (nm, rings_in, trueR) in plants:
        at, bo = hex_lattice_core(rings_in)
        im = render_df(at, bo, px_per_A=8.0, noise=0.02, seed=1)
        cs = ring_sweep(im, 8.0)
        ok, mode, run = stable(cs)
        vals = [c for c in cs if c is not None]
        pl.append({"plant": nm, "true_rings": trueR, "sweep": cs,
                   "stable": bool(ok), "stable_need4": bool(run >= 4),
                   "mode": mode, "run": run,
                   "max_rings_over_sweep": max(vals) if vals else 0,
                   "over_counts": bool(max(vals, default=0) > trueR),
                   "mode_correct": bool(mode == trueR)})
    report["plants_under_stability_gate"] = pl

    # --- the SAME plants through the real-data preprocessing ---------------
    # Without this the "measured frames are unstable" claim is not a controlled
    # comparison: the measured frames get prep(), the bare plants do not.
    plprep, rg = [], np.random.default_rng(11)
    for (nm, rings_in, trueR) in plants:
        at, bo = hex_lattice_core(rings_in)
        im = realistic(at, bo, 8.0)
        cs = ring_sweep(prep(im, 8.0), 8.0)
        ok, mode, run = stable(cs)
        v = [c for c in cs if c is not None]
        plprep.append({"plant": nm, "true_rings": trueR, "sweep": cs,
                       "stable": bool(ok), "stable_need4": bool(run >= 4),
                       "mode": mode, "max_rings_over_sweep": max(v) if v else 0,
                       "over_counts": bool(max(v, default=0) > trueR),
                       "mode_correct": bool(mode == trueR)})
    # pure substrate, no molecule at all: must not produce rings
    noise_only = rg.normal(0, 1.0, (210, 219))
    cs_n = ring_sweep(prep(noise_only, 7.31), 7.31)
    vn = [c for c in cs_n if c is not None]
    report["plants_through_real_preprocessing"] = plprep
    report["n_plants_prep_over_counting"] = sum(1 for p in plprep if p["over_counts"])
    report["n_plants_prep_mode_correct"] = sum(1 for p in plprep if p["mode_correct"])
    report["noise_only_frame"] = {"sweep": cs_n,
                                  "max_rings": max(vn) if vn else 0}
    report["n_plants"] = len(pl)
    report["n_plants_stable_and_correct"] = sum(
        1 for p in pl if p["stable"] and p["mode_correct"])
    report["n_plants_over_counting"] = sum(1 for p in pl if p["over_counts"])
    report["n_plants_mode_correct"] = sum(1 for p in pl if p["mode_correct"])

    # --- the same gate on every real frame --------------------------------
    mols = sorted(d for d in os.listdir(NC) if os.path.isdir(os.path.join(NC, d)))
    real = {}
    n_frames = n_stable = 0
    for m in mols:
        frames = sorted(glob.glob(os.path.join(NC, m, "*FreqX1.nc")))
        recs = []
        for p in frames:
            try:
                raw, px = read_nc(p)
            except Exception:
                continue
            cs = ring_sweep(prep(raw, px), px)
            ok, mode, run = stable(cs)
            vals = [c for c in cs if c is not None]
            recs.append({"frame": os.path.basename(p), "sweep": cs,
                         "stable": bool(ok), "stable_need4": bool(run >= 4),
                         "mode": mode, "run": run,
                         "spread": (max(vals) - min(vals)) if vals else None})
            n_frames += 1
            n_stable += int(bool(ok))
        sp = [r["spread"] for r in recs if r["spread"] is not None]
        real[m] = {"n_frames": len(recs),
                   "n_stable": sum(1 for r in recs if r["stable"]),
                   "median_ring_count_spread": float(np.median(sp)) if sp else None,
                   "max_ring_count_seen": max(
                       (max([c for c in r["sweep"] if c is not None], default=0)
                        for r in recs), default=0),
                   "frames": recs}
    report["real"] = real
    report["n_real_frames"] = n_frames
    report["n_real_frames_stable"] = n_stable
    report["frac_real_frames_stable"] = round(n_stable / max(n_frames, 1), 4)
    n4 = sum(1 for m in real for r in real[m]["frames"] if r["stable_need4"])
    report["n_real_frames_stable_need4"] = n4

    # --- constraint engine on the by-eye annotations ----------------------
    mur = load_combined_csv("Murchison_combined_formulas_final.csv")
    ace_rows, _ = load_dbe_table("Acetone")
    # the published acetone table repeats formulas; de-duplicate so the
    # denominator is a count of distinct formulas, not of rows
    seen_ace = {}
    for r in ace_rows:
        seen_ace.setdefault((r["C"], r["H"], r["N"], r["O"]),
                            dict(r, S=0, Na=0, Mg=0, Fe=0))
    ace = list(seen_ace.values())
    ann = []
    with open(os.path.join(HERE, "annotations.csv")) as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("molecule"):
                continue
            p = line.strip().split(",")
            if len(p) < 6:
                continue
            ann.append({"molecule": p[0], "frame": p[1], "rmin": int(p[2]),
                        "rmax": int(p[3]), "nside": int(p[4])})
    assigned = {}
    for a in ann:
        per = {}
        for lname, lst in (("posESI_all", mur), ("acetone_fraction", ace)):
            union, stages_any, support = {}, None, {}
            hyps = 0
            for h in range(a["rmin"], a["rmax"] + 1):
                n_core_max = 4 * h + 2            # cata-condensed, no internal vertex
                n_core_min = 4 * h + 2 - (h - 1) if h > 1 else 6   # most peri-fused
                for nc in (n_core_min, n_core_max):
                    hyps += 1
                    keep, stages = shortlist(lst, rings=h, n_core=nc,
                                             n_side=a["nside"], ion_mode="either",
                                             core_tol=1)
                    union.update(keep)
                    for k in keep:
                        support[k] = support.get(k, 0) + 1
                    stages_any = stages
            # Confidence: the fraction of skeletal hypotheses consistent with the
            # by-eye reading under which a formula survives. Uniform over the
            # read interval; it is a support fraction, not a calibrated posterior.
            ranked = sorted(union.keys(),
                            key=lambda k: (-support[k], union[k]["C"], union[k]["H"]))
            per[lname] = {"n_measured": len(lst), "n_final": len(union),
                          "n_hypotheses": hyps,
                          "reduction_factor": round(len(lst) / max(len(union), 1), 1),
                          "example_stages_last_h": stages_any,
                          "ranked": [[k, round(support[k] / hyps, 3)] for k in ranked],
                          "top": ranked[:15]}
        assigned[a["molecule"]] = {"annotation": a, "shortlists": per}
    report["constrained_assignment"] = assigned
    report["n_molecules_annotated"] = len(ann)

    with open(os.path.join(RES, "04_stability_and_assign.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    print("plants: %d/%d stable AND ring count correct; %d/%d over-counted"
          % (report["n_plants_stable_and_correct"], report["n_plants"],
             report["n_plants_over_counting"], report["n_plants"]))
    print("real frames: %d stable of %d (%.1f%%) across %d molecules; "
          "at need=4, %d of %d"
          % (n_stable, n_frames, 100 * report["frac_real_frames_stable"],
             len(mols), report["n_real_frames_stable_need4"], n_frames))
    for m, v in real.items():
        print("  %-4s frames %2d, stable %2d, median ring-count spread over the "
              "sweep %s, max rings seen %d"
              % (m, v["n_frames"], v["n_stable"],
                 v["median_ring_count_spread"], v["max_ring_count_seen"]))
    for m, v in assigned.items():
        for ln, s in v["shortlists"].items():
            print("  %-4s %-17s %6d -> %4d formulas (%.0fx)"
                  % (m, ln, s["n_measured"], s["n_final"], s["reduction_factor"]))


if __name__ == "__main__":
    main()
