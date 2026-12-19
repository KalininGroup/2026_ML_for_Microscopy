import json
import numpy as np

# --- settings ---
DATASETS = [1, 2, 3, 4]
SWEEP = {1: "+2 to -2 V", 2: "-2 to +2 V", 3: "+2 to -2 V", 4: "-2 to +2 V"}
PAIR = {1: 2, 3: 4}               # same defects, opposite sweep directions
ONSET_SIGMA = 5.0                 # background "conducting" once |I_bg - plateau| > 5 noise
EDGE_MARGIN = 0.3                 # V kept away from the conduction-band onset
GAP_LOW = -1.0                    # V: lower end of the in-gap search
EDGE_NM = {1: 3.0, 2: 3.0, 3: 1.0, 4: 1.0}

out = {}
for ds in DATASETS:
    d = json.load(open("results/iv_%d.json" % ds))
    size = d["px_nm"] * 256
    # background conduction window from the strongest defect's ring (all rings agree)
    ref = d["defects"][0]["iv"]
    ok = [p for p in ref if p["ok"]]
    V = np.array([p["v"] for p in ok])
    Ib = np.array([p["i_bg"] for p in ok])
    near0 = np.abs(V) <= 0.3
    plateau = np.median(Ib[near0])
    noise = 1.4826 * np.median(np.abs(Ib[near0] - plateau)) + 1.0
    on = np.abs(Ib - plateau) > ONSET_SIGMA * noise
    pos_on = V[(V > 0) & on]
    neg_on = V[(V < 0) & on]
    v_cb = float(pos_on.min()) if len(pos_on) else None
    v_vb = float(neg_on.max()) if len(neg_on) else None
    rows = []
    for de in d["defects"]:
        okd = [p for p in de["iv"] if p["ok"]]
        Vd = np.array([p["v"] for p in okd])
        t = np.array([p["t"] for p in okd])
        c = np.array([p["contrast"] for p in okd])
        high = Vd >= 1.5
        kind = "suppresses conduction" if np.mean(c[high]) < 0 else "enhances conduction"
        # in-gap: strongest significant contrast between the band edges
        lo = GAP_LOW
        hi = (v_cb if v_cb is not None else 2.0) - EDGE_MARGIN
        gap = (Vd > lo) & (Vd < hi)
        ingap = None
        if gap.any():
            j = np.flatnonzero(gap)[np.argmax(np.abs(t[gap]))]
            if abs(t[j]) >= 3:
                ingap = dict(v=float(Vd[j]), contrast_pa=float(c[j]), t=float(t[j]))
        untracked = [p["v"] for p in okd if not p["tracked"]]
        indist = [p["v"] for p in okd if not p["distinguishable"]]
        near_edge = min(de["x_nm"], de["y_nm"], size - de["x_nm"], size - de["y_nm"]) < EDGE_NM[ds]
        rows.append(dict(defect=de["defect"], x_nm=round(de["x_nm"], 2), y_nm=round(de["y_nm"], 2),
                         frames=de["n_frames_detected"], significant_biases=de["n_significant_biases"],
                         kind=kind, contrast_at_2V_pa=round(float(c[np.argmax(Vd)]), 1),
                         in_gap_state=ingap, indistinguishable_v=indist, position_interpolated_v=untracked,
                         near_edge=bool(near_edge)))
    out[ds] = dict(sweep=SWEEP[ds], size_nm=size, bg_plateau_pa=round(float(plateau), 1),
                   bg_noise_pa=round(float(noise), 1), cb_onset_v=v_cb, vb_onset_v=v_vb, defects=rows)
    print("D%d (%s, %.0f nm): background on above %s V and below %s V" % (ds, SWEEP[ds], size, v_cb, v_vb))
    for r in rows:
        ig = r["in_gap_state"]
        print("   #%d (%.1f,%.1f) nm %s; 2V contrast %+.0f pA; in-gap %s%s" % (
            r["defect"], r["x_nm"], r["y_nm"], r["kind"], r["contrast_at_2V_pa"],
            "%+.1f V (%+.1f pA, t=%.1f)" % (ig["v"], ig["contrast_pa"], ig["t"]) if ig else "none",
            "  [near edge]" if r["near_edge"] else ""))
json.dump(out, open("results/physics.json", "w"), indent=1)
