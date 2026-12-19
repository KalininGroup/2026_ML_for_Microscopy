"""Track B step 4: does the Si calibration transfer to the MnTe pattern (same session, same L, 5 min later)?

Correct each MnTe spot with the Si-fitted profile (undo M(e, ang) and camLCal), convert to |g|, and compare
with NiAs-type MnTe reflections. Also fit MnTe's own scale (camLCal) for comparison.
Run from the repo root: python c1_trackB/mnte_check.py   -> c1_trackB/mnte_check.json
"""
import json
import numpy as np
from common import load, detect, friedel_centre, M, mnte_d

D = load("mnte"); k_nom = float(D["k_per_px_invA"])
si = json.load(open("c1_trackB/si_direct.json"))
cam, e, ang = si["par"][2:5]
ref = mnte_d(); dref = np.array(list(ref)); gref = 1 / dref


def mismatch(g, gmin=0.25, gmax=1.0):
    g = g[(g > gmin) & (g < gmax)]
    rel = (g[:, None] - gref[None, :]) / gref[None, :]
    j = np.abs(rel).argmin(1)
    return g, rel[np.arange(len(g)), j], j


if __name__ == "__main__":
    out = {}
    for f in (0, 1):
        sp, c0, _ = detect(D["frames"][f])            # detect and centre once per frame
        xy = sp[:, :2]
        c, npair = friedel_centre(xy, c0, search=8)
        v = (xy - c) * k_nom
        g_raw = np.hypot(*v.T)                          # nominal, no correction
        g_ell = np.hypot(*(np.linalg.inv(M(e, ang)) @ v.T))   # ellipse undone
        gg, rel, j = mismatch(g_ell / cam)
        ok = np.abs(rel) < 0.01
        sc = np.arange(0.97, 1.07, 0.0002)
        cnt = [(np.abs(mismatch(g_ell / s)[1]) < 0.005).sum() for s in sc]
        s_best = float(sc[int(np.argmax(cnt))])
        g2, rel2, j2 = mismatch(g_ell / s_best); ok2 = np.abs(rel2) < 0.005
        _, rel3, _ = mismatch(g_raw / cam)
        r = dict(n_spots=len(xy), friedel_pairs=npair, centre=c.tolist(), n_in_range=len(gg),
                 si_cal_within_1pct=int(ok.sum()), si_cal_median_rel=float(np.median(rel[ok])),
                 si_cal_mad_rel=float(np.median(np.abs(rel[ok] - np.median(rel[ok])))),
                 own_camLCal=s_best, own_within_0p5pct=int(ok2.sum()), own_median_rel=float(np.median(rel2[ok2])),
                 si_corr_median_abs_rel=float(np.median(np.abs(rel[ok]))),
                 no_ellip_corr_median_abs_rel=float(np.median(np.abs(rel3[np.abs(rel3) < 0.01]))),
                 reflections_seen={f"{dref[k]:.3f} A {ref[dref[k]]}": int((j2[ok2] == k).sum()) for k in sorted(set(j2[ok2]))})
        out[f"frame{f}"] = r
        print(f"frame {f}: spots {len(xy)} (Friedel pairs {npair}), {len(gg)} with 0.25<g<1.0 1/A, centre {c.round(2)}")
        print(f"  Si calibration (camLCal {cam:.4f}): {ok.sum()} within 1 %; median offset {100*r['si_cal_median_rel']:+.2f} % (MAD {100*r['si_cal_mad_rel']:.2f} %)")
        print(f"  MnTe's own camLCal {s_best:.4f} ({100*(s_best/cam-1):+.2f} % vs Si): {ok2.sum()} within 0.5 %")
        print(f"  median |rel| with ellipse correction {100*r['si_corr_median_abs_rel']:.2f} %, without {100*r['no_ellip_corr_median_abs_rel']:.2f} %")
        print("  reflections (own scale):", r["reflections_seen"])
    json.dump(out, open("c1_trackB/mnte_check.json", "w"), indent=1)


def low_g_scan(frame, gmin=0.25, gmax=0.58, tol=0.005):
    """Sparse-ring test: only d > 1.72 A, where MnTe lines are >= 1.7 % apart. Count spots within tol of a
    line as a function of camLCal; the median over the scan is the chance level (null)."""
    sp, c0, _ = detect(D["frames"][frame]); xy = sp[:, :2]; I = sp[:, 2]
    c, _ = friedel_centre(xy, c0, search=8)
    g_ell = np.hypot(*(np.linalg.inv(M(e, ang)) @ ((xy - c) * k_nom).T))
    sc = np.arange(0.95, 1.09, 0.0005)
    def cnt(s, w=False):
        g, rel, _ = mismatch(g_ell / s, gmin, gmax); return int((np.abs(rel) < tol).sum())
    n = np.array([cnt(s) for s in sc])
    k = int(n.argmax())
    # width of the peak: scales within 1 count of the max
    top = sc[n >= n.max() - 1]
    return dict(scale_best=float(sc[k]), count_best=int(n[k]), count_null_median=float(np.median(n)),
                count_null_p90=float(np.percentile(n, 90)), count_at_si=cnt(cam), n_low_g=int(((g_ell / cam > gmin) & (g_ell / cam < gmax)).sum()),
                top_range=[float(top.min()), float(top.max())]), sc, n


if __name__ == "__main__":
    print("low-g sparse-ring test (0.25 < g < 0.58 1/A, tol 0.5 %):")
    for f in (0, 1):
        r, sc, n = low_g_scan(f)
        out[f"frame{f}"]["low_g"] = r
        print(f"  frame {f}: best camLCal {r['scale_best']:.4f} ({r['count_best']} of {r['n_low_g']} spots; chance median {r['count_null_median']:.0f}, p90 {r['count_null_p90']:.0f});"
              f" at Si value {cam:.4f}: {r['count_at_si']}; near-max range {r['top_range'][0]:.4f}-{r['top_range'][1]:.4f}")
    json.dump(out, open("c1_trackB/mnte_check.json", "w"), indent=1)
