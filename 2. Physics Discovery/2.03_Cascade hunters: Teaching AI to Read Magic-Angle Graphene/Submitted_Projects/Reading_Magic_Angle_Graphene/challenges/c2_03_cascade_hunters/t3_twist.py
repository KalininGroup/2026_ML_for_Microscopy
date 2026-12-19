"""Task 3, step 4, LAST: compare the blind results with the twist angle that the authors measured (twist_angle_deg in each meta.json).
This is the only file of the task that reads that key. It was written and first run after t3_features.py, t3_bias.py and t3_real_qmc.py had produced
their final outputs; it reads the blind results from results/t3_features.json and stores the hash of that file next to the comparison, so that a
later change of the blind fit would show. Nothing computed here goes back into a fit.
python t3_twist.py -> results/t3_twist.json, printed table"""
import hashlib, json
import numpy as np
import cascade_hunters as ch
import t3
from t3_features import SAMPLES

if __name__ == "__main__":
    raw = open(t3.OUT / "t3_features.json", "rb").read(); B = json.loads(raw); out = dict(blind_file_sha256=hashlib.sha256(raw).hexdigest(), samples={}); cal = {}
    for ds, pan, side, label in SAMPLES:
        x = ch.load_experiment(ds, pan); pm = x["panel_meta"]; tw = pm.get("twist_angle_deg"); cal[label] = pm["gate_to_filling"]["V_per_nu"]
        F = B["samples"][label]["fits"]; a, w = F["systematic/all"], F["systematic/windows"]; br = F["systematic/branches"]
        inside = None if tw is None else bool(a["region"]["theta"][0] - .01 <= tw <= a["region"]["theta"][1] + .01)
        out["samples"][label] = dict(authors_twist=tw, authors_strain_percent=pm.get("heterostrain_percent"), blind_best=a["best"], blind_theta_region=a["region"]["theta"], chi2=a["chi2"], n=a["n"], authors_inside_region=inside,
                                     authors_inside_grid=None if tw is None else bool(1.0 <= tw <= 1.1), note=x["meta"].get("twist_angle_note"))
        print(f"{label:30s} authors {tw} deg | blind, all features: best theta {a['best'][0]:.2f} (68 % region {a['region']['theta']}, chi2 {a['chi2']:.0f} on {a['n']}) | windows only {w['region']['theta']} | branches only {br['region']['theta']}"
              f" | authors' value inside our region: {inside}; inside the theory grid 1.00-1.10: {out['samples'][label]['authors_inside_grid']}")
    for ds in ("wong2020", "oh2021", "choi2021natphys"): print(ds, "note:", ch.load_experiment(ds, "fig1c" if ds == "oh2021" else "fig4a" if ds.startswith("choi") else "fig1c_low_res")["meta"].get("twist_angle_note"))
    # Blind statement made before this file was run: the gate calibrations of Wong (9.48 V per electron) and Oh (12.12) differ by 28 %.
    # With the same gate capacitance, the carrier density of a full moire band scales as the twist angle squared, so the two maps would differ in angle by sqrt(12.12 / 9.48).
    r = float(np.sqrt(cal["Oh AA holes"] / cal["Wong AA holes"])); a, b = out["samples"]["Oh AA holes"]["authors_twist"], out["samples"]["Wong AA holes"]["authors_twist"]
    out["gate_ratio"] = dict(predicted_angle_ratio_oh_over_wong_if_same_gate=r, authors_ratio=None if not (a and b) else a / b); print("Oh / Wong twist angle: from the gate calibrations, if the gate is the same: %.3f | authors: %s" % (r, out["gate_ratio"]["authors_ratio"]))
    json.dump(out, open(t3.OUT / "t3_twist.json", "w"), indent=1)
