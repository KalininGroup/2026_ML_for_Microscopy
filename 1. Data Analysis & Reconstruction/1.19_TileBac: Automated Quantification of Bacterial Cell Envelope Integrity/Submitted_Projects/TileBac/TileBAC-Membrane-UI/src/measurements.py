"""Per-cell summaries and the notebook's one-to-one center matching."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def matches(events, threshold=10):
    im, om = [[e for e in events if e["accepted"] and e["membrane"] == m]
              for m in ("IM", "OM")]
    if not im or not om:
        return []
    distances = cdist(*[[(e["gap_x"], e["gap_y"]) for e in group] for group in (im, om)])
    costs = np.where(distances <= threshold, distances, (max(distances.shape)+1)*(threshold+1))
    return [{"IM gap ID": im[i]["gap_id"], "OM gap ID": om[j]["gap_id"],
             "Distance (px)": round(float(distances[i, j]), 2)}
            for i, j in zip(*linear_sum_assignment(costs)) if distances[i, j] <= threshold]


def measurements(a, b, trace, events):
    layers = []
    for name, summary, count, length, continuity in [
        ("IM", a, "im_break_count", "missing_im_length_nm", "im_continuity_index"),
        ("OM", b, "biological_break_count", "missing_om_length_nm", "membrane_continuity_index")]:
        if summary:
            layers.append({"Membrane": name, "Detected gaps": summary[count],
                           "Total gap length (nm)": summary[length],
                           "Estimated continuity (%)": round(100 * summary[continuity], 2),
                           "Polar": summary["polar_breaks"], "Lateral": summary["lateral_breaks"]})
    morphology, profile = {}, []
    if b:
        morphology = {"Separation (nm)": b["periplasm_thick_mean_nm"],
                      "SD (nm)": b["periplasm_thick_std_nm"],
                      "CV": b["periplasm_thick_cv"],
                      "Mean curvature (1/nm)": b["curvature_mean_inv_nm"],
                      "Peak curvature (1/nm)": b["curvature_max_inv_nm"]}
        xs, ys, width, present, curvature, in_bounds = trace
        for ix in np.array_split(np.arange(len(xs)), min(40, len(xs))):
            supported = ix[present[ix] & in_bounds[ix]]
            profile.append({"X": round(float(xs[ix].mean()), 1), "Y": round(float(ys[ix].mean()), 1),
                            "Separation (nm)": round(float(width[supported].mean()), 2) if supported.size else None,
                            "Curvature (1/nm)": round(float(curvature[ix].mean()), 5)})
    return {"layers": layers, "morphology": morphology, "profile": profile,
            "pairs_10px": matches(events) if a and b else None}
