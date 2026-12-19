"""Comparison of the tapping twin with published results (SIMULATED twin vs published SIMULATIONS/experiments). Written before running:
Source opened: R. Garcia and A. San Paulo, Phys. Rev. B 60, 4961 (1999), open PDF at wp.icmm.csic.es/forcetool (read in full for sections II-III).
Published setup: point-mass cantilever, DMT contact, R = 20 nm, Q = 400, f0 = 350 kHz, k = 40 N/m, SiO2 (E = 70 GPa, nu 0.3, H = 6.4e-20 J), free amplitudes A0 = 10, 30, 60 nm, drive at resonance.
Published statements: (a) amplitude-vs-separation curve is steplike for A0 = 10 and 30 nm and continuous for A0 = 60 nm; (b) the transition moves to larger zc/A0 as A0 grows: 0.67 (6.7 nm) for 10 nm, 0.97 (58 nm) for 60 nm;
(c) for A0 = 30 and 60 nm there are separations where the attractive regime also involves short-range repulsive forces (intermittent contact, net force still attractive).
Twin settings (assumptions, not in the paper's text I read): E* = 49 GPa (SiO2 70 GPa against a silicon tip 130 GPa, nu 0.3), H = 0.064 nN nm, a0 = 0.3 nm (run 1, saved as out/compare_literature_run1_a0_0p3.json). After run 1 I noticed the paper's adhesion is 4 pi R gamma (gamma 31 mJ/m2 = 7.8 nN here) while my a0 = 0.3 nm gives H R/(6 a0^2) = 2.4 nN; the matching a0 = sqrt(H/(24 pi gamma)) = 0.165 nm (the usual DMT value), used for run 2 (default). Criteria unchanged.
Measures defined before the run (step later changed to 0.05 nm after the independent review; same measures): step = 0.025 A0 in the first version; transition position = zc/A0 at the largest single-step INCREASE of amplitude on the approach curve; 'steplike' = that increase >= 0.15 A0; 'intermittent contact inside the attractive regime' = points with gap_min < a0 and mean force < 0.
Tolerance for (b): +-0.1 in zc/A0 (the twin has different a0 and adhesion model). SIMULATED. Writes out/compare_literature.json."""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); sys.path.insert(0, ROOT); RES = os.path.join(ROOT, "results")
import numpy as np
from afm_twin import tapping as tp
A0NM = float(sys.argv[1]) if len(sys.argv) > 1 else 0.165; STEP_NM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05   # nm. The first version of this script used 0.025 A0 (0.25 nm at A0 = 10 nm); stored in results/before_review_fixes/
tip = tp.Tip(20.0, hamaker=0.064, a0=A0NM); mat = tp.Material(E_star=49.0); res = {}
for A0 in (10.0, 30.0, 60.0):
    c = tp.Cantilever(k=40.0, f0_kHz=350.0, Q=400.0, A0=A0); step = STEP_NM; zs = np.arange(1.4*A0, 0.15*A0, -step); st = None; pts = []
    for z in zs:
        r, st = tp.steady(c, tip, mat, z, state=st, measure_periods=30); pts.append(dict(zc=float(z), A=float(r["A"]), phase=float(np.degrees(r["phase"])), gap_min=float(r["gap_min"]), F_mean=float(r["F_mean"]), F_peak=float(r["F_peak"])))
    A = np.array([p["A"] for p in pts]); dA = np.diff(A); i = int(np.argmax(dA)); inter = [p["zc"]/A0 for p in pts if p["gap_min"] < A0NM and p["F_mean"] < 0]
    att = [p["zc"]/A0 for p in pts if p["phase"] > 90.0]; res["A0_%d" % A0] = dict(lowest_zc_over_A0_with_phase_above_90=(min(att) if att else None), max_increase_over_A0=float(dA[i]/A0), transition_zc_over_A0=float(zs[i+1]/A0), steplike=bool(dA[i]/A0 >= 0.15), n_points=len(pts), intermittent_contact_in_attractive_points=len(inter),
                              intermittent_zc_over_A0_range=[min(inter), max(inter)] if inter else None, points=pts)
pub = {"A0_10": 0.67, "A0_60": 0.97}
res["comparison"] = dict(published_steplike={"A0_10": True, "A0_30": True, "A0_60": False}, twin_steplike={k: res[k]["steplike"] for k in ("A0_10", "A0_30", "A0_60")},
                         published_transition_zc_over_A0=pub, twin_transition_zc_over_A0={k: res[k]["transition_zc_over_A0"] for k in ("A0_10", "A0_30", "A0_60")},
                         transition_within_0p1={k: bool(abs(res[k]["transition_zc_over_A0"]-v) <= 0.1) for k, v in pub.items()},
                         intermittent_in_attractive_30_60={k: res[k]["intermittent_contact_in_attractive_points"] > 0 for k in ("A0_30", "A0_60")})
# POST-HOC addition (not in the pre-run measures): contact onset = largest zc/A0 where amplitude is below 0.98 A0, and the smallest zc/A0 reached by the jump-free branch
for k in ("A0_10", "A0_30", "A0_60"):
    A0v = float(k.split("_")[1]); pts = res[k]["points"]; on = [p["zc"]/A0v for p in pts if p["A"] < 0.98*A0v]; res[k]["posthoc_onset_zc_over_A0"] = max(on) if on else None
res["comparison"]["posthoc_onset_zc_over_A0"] = {k: res[k]["posthoc_onset_zc_over_A0"] for k in ("A0_10", "A0_30", "A0_60")}
os.makedirs(RES, exist_ok=True); json.dump(res, open(os.path.join(RES, "compare_literature.json" if A0NM == 0.165 else "compare_literature_a0_%g.json" % A0NM), "w"), indent=1); print(json.dumps(res["comparison"], indent=1))
