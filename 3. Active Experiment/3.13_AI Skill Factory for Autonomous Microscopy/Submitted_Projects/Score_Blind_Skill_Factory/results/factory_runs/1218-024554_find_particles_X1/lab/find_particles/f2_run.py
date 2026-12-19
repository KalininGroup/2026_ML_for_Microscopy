"""f2: run the try1 skill on seeds; print F1, focus, e, ground-truth true defocus, and size-estimate quality."""
import importlib.util, json, math, sys
import numpy as np
from factory.twin import twin, bench

SK = sys.argv[1]
spec = importlib.util.spec_from_file_location("s1", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(a) for a in sys.argv[2:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        df_start = sk.metrics(m)["defocus_nm"]
        res = mod.run(m, debug=True, **params)
        df_end = sk.metrics(m)["defocus_nm"]
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print("seed", seed, params, "OK" if ok else "FAIL", det, "%.1f s" % res["seconds"], "images", res["n_images"])
        print("  true defocus start %.0f end %.0f nm; fitted focus offset %.2f um (expected %.2f); scan %s" % (
            df_start, df_end, res["focus_offset_um"], -df_start / 1000.0, np.round(res["contrast_scan"] or [], 5)))
        print("  e_all %.2f e_dark %s (%s, pairs %d / dark %d); linked %d/%d notes %s" % (
            res["fringe_inflation_nm"], res["fringe_inflation_dark_nm"], res["inflation_source"], res["inflation_pairs"],
            res["inflation_dark_pairs"], res["tiles_linked"], res["n_tiles"], res["notes"]))
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        P = np.array([[p["x_nm"], p["y_nm"]] for p in allp])
        Dt = np.array([p["equivalent_diameter_nm"] for p in allp])
        At = np.array([sk._aspect(p) for p in allp])
        dets = np.array([[d[0] + ox, d[1] + oy] + list(d[2:4]) for d in res["detections"]])
        rows = []
        for d in dets:
            dd = np.hypot(P[:, 0] - d[0], P[:, 1] - d[1])
            j = np.argmin(dd)
            if dd[j] <= 0.5 * Dt[j] + 5:
                rows.append((Dt[j], At[j], d[2], d[3]))
        rows = np.array(rows)
        if len(rows):
            for lo, hi in ((0, 15), (15, 25), (25, 40), (40, 70), (70, 300)):
                s = (rows[:, 0] >= lo) & (rows[:, 0] < hi) & (rows[:, 1] < 1.6)
                if s.sum() > 3:
                    r = rows[s, 2] / rows[s, 0]
                    print("   round true D %3d-%3d n=%3d est/true median %.2f p10 %.2f p90 %.2f" % (lo, hi, s.sum(), np.median(r), np.percentile(r, 10), np.percentile(r, 90)))
            s = rows[:, 1] >= 3
            if s.sum() > 3:
                r = rows[s, 2] / rows[s, 0]
                ra = rows[s, 3] / rows[s, 1]
                print("   rods n=%d est/true D median %.2f p10 %.2f p90 %.2f ; aspect est/true median %.2f p10 %.2f p90 %.2f" % (
                    s.sum(), np.median(r), np.percentile(r, 10), np.percentile(r, 90), np.median(ra), np.percentile(ra, 10), np.percentile(ra, 90)))
