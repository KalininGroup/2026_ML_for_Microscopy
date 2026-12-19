"""Run the validated extractor + constraint engine on the real HR-AFM maps.

Scale is read from each NetCDF file's own dx attribute, never assumed.
Every molecule is gated by the lattice-scale check; a molecule that fails the
gate is reported OPEN, not assigned.
"""
import os, sys, glob, json
import numpy as np
from scipy.io import netcdf_file
from scipy.ndimage import gaussian_filter, uniform_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formula_db import load_combined_csv, load_dbe_table, formula_str, dbe_neutral, RES
from skeleton import extract_skeleton, check_lattice_scale
from constrain import shortlist

HERE = os.path.dirname(os.path.abspath(__file__))
NC = os.path.join(HERE, os.pardir, "data", "nc")

# Frame selection rule, fixed before any shortlist was computed and applied
# uniformly to every molecule: among all constant-height FreqX1 frames of a
# molecule, keep those that pass the lattice-scale gate, and take the one that
# resolves the most rings (ties broken by longer skeleton). This is the usual
# experimental practice of imaging a height series and using the slice where
# the bond network resolves. No frame was chosen after seeing its shortlist.


def read_nc(path):
    f = netcdf_file(path, "r", mmap=False)
    img = np.array(f.variables["FloatField"].data).squeeze().astype(float)
    dx = float(np.array(f.variables["dx"].data))   # Angstrom per pixel
    rangex = float(np.array(f.variables["rangex"].data))
    f.close()
    return img, 1.0 / dx, rangex


def flatten(img, px_per_A):
    """Remove the slow scanner background: subtract a wide moving average.
    Width is 6 A, far larger than a C-C bond, so bonds are preserved."""
    w = max(3, int(round(6.0 * px_per_A)))
    return img - uniform_filter(img, size=w, mode="nearest")


def main():
    mur = load_combined_csv("Murchison_combined_formulas_final.csv")
    ace_rows, _ = load_dbe_table("Acetone")
    ace = [dict(r, Na=0, Mg=0, Fe=0) for r in ace_rows]
    out = {"n_measured_posESI": len(mur), "n_measured_acetone": len(ace),
           "molecules": {}}
    mols = sorted(d for d in os.listdir(NC) if os.path.isdir(os.path.join(NC, d)))
    for mol in mols:
        frames = sorted(glob.glob(os.path.join(NC, mol, "*FreqX1.nc")))
        tried, passed = 0, []
        for path in frames:
            tried += 1
            try:
                raw, px, rangex = read_nc(path)
            except Exception:
                continue
            img = gaussian_filter(flatten(raw, px), sigma=0.8)
            feat = extract_skeleton(img, px, frac=0.55)
            if not feat.get("ok") or feat["rings"] < 1:
                continue
            gate, msg = check_lattice_scale(feat)
            if gate is not True:
                continue
            passed.append((feat["rings"], feat["skeleton_px"], path, px,
                           rangex, feat, msg))
        rec = {"n_frames_tried": tried, "n_frames_passing_gate": len(passed)}
        if not passed:
            rec["status"] = "OPEN"
            rec["reason"] = ("no frame of %d passed the lattice-scale gate"
                             % tried)
            out["molecules"][mol] = rec
            continue
        passed.sort(key=lambda t: (t[0], t[1]), reverse=True)
        _, _, path, px, rangex, feat, msg = passed[0]
        rec.update({"frame": os.path.basename(path), "px_per_A": round(px, 3),
                    "scan_range_A": round(rangex, 2),
                    "lattice_gate": msg, "gate_passed": True,
                    "features": {k: (round(v, 3) if isinstance(v, float) else v)
                                 for k, v in feat.items()}})
        for lname, lst in (("posESI_all", mur), ("acetone_fraction", ace)):
            keep, stages = shortlist(lst, rings=feat["rings"],
                                     n_core=feat["n_core"], n_side=0,
                                     ion_mode="pos")
            rec.setdefault("shortlists", {})[lname] = {
                "n_final": len(keep),
                "reduction_factor": round(len(lst) / max(len(keep), 1), 1),
                "stages": stages,
                "top": sorted(keep.keys(),
                              key=lambda k: (keep[k]["C"], keep[k]["H"]))[:12]}
        rec["status"] = "ASSIGNED_SHORTLIST"
        out["molecules"][mol] = rec

    n_ok = sum(1 for v in out["molecules"].values()
               if v.get("status") == "ASSIGNED_SHORTLIST")
    out["n_molecules"] = len(out["molecules"])
    out["n_shortlisted"] = n_ok
    out["n_open"] = len(out["molecules"]) - n_ok
    with open(os.path.join(RES, "03_real_images.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("molecules attempted: %d; shortlist produced: %d; OPEN: %d"
          % (out["n_molecules"], n_ok, out["n_open"]))
    for m, v in sorted(out["molecules"].items()):
        if v.get("status") == "ASSIGNED_SHORTLIST":
            s = v["shortlists"]["posESI_all"]
            print("  %-4s h=%d C_core=%d -> %d formulas (%.0fx reduction of %d)"
                  % (m, v["features"]["rings"], v["features"]["n_core"],
                     s["n_final"], s["reduction_factor"], out["n_measured_posESI"]))
        else:
            print("  %-4s OPEN: %s" % (m, v.get("reason")))


if __name__ == "__main__":
    main()
