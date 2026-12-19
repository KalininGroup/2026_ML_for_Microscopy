"""No-fit jump rate of a flat 4-fold Si (SiC4 in a divacancy) at 100 kV from the fine-tune v2 threshold map of its C
neighbour (curta_out/md_thr_ft2_si4_nb_p_*.json; the site is flat, so both beam sides use the same map), with and
without the 3-fold site's thermal threshold spread (md_spread_ft2.json; not measured for the 4-fold site).
4 C neighbours per Si. Compared with the finder's 4f+ class (dynamics.json), which is mostly not planar SiC4
(coordination section), so this is a prediction for a true SiC4, not a test. -> kv_si4.json"""
import os, glob, json, numpy as np
os.environ["VIB"] = ""; os.environ["MAP"] = "ft2_"
import kv60_check as K
from ed_angle import load_tab, make_fn
fn = make_fn(load_tab(glob.glob("curta_out/md_thr_ft2_si4_nb_p*.json")), 1); vr = K.vrms_of(K.PH); D = 6.33e5 * 1e-8
sE = json.load(open("md_spread_ft2.json"))["pooled_sd"]; x, w = np.polynomial.hermite_e.hermegauss(5); w = w / w.sum()
s0 = K.sig(1e5, fn, 0.0, vr); s1 = sum(wi * K.sig(1e5, fn, sE * xi, vr) for xi, wi in zip(x, w))
out = {k: dict(sigma_C_b=float(s), p_per_frame=float(1 - np.exp(-4 * s * D))) for k, s in (("no spread", s0), (f"spread {sE:.2f} eV", s1))}
print(out); json.dump(out, open("kv_si4.json", "w"), indent=1)
