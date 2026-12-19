"""Active-diagnosis case table builder (SIMULATED). Round 1 generator (frozen, src/) with two new surface families for the unseen split.
usage: gen.py split seed0 n_per_cause out.json"""
import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "..", "src")); sys.path.insert(0, H)
import numpy as np
from scipy.ndimage import gaussian_filter
import cases, diag, afm

def surface_new(r, family, L):
    n = int((L+2*cases.PAD)/cases.DS)+2; xs = np.arange(n)*cases.DS-cases.PAD; X, Y = np.meshgrid(xs, xs); h = np.zeros(n*n).reshape(n, n)
    def rough(amp, corr): f = gaussian_filter(r.normal(size=(n, n)), corr/cases.DS); return f/np.std(f)*amp
    if family == "pillars":
        h += rough(cases._u(r, 0.2, 0.6), 25.0); pitch = cases._u(r, 90, 150); rad = cases._u(r, 18, 40); ht = cases._u(r, 3, 10); ox, oy = r.uniform(0, pitch, 2)
        for cx in np.arange(-pitch+ox, L+pitch, pitch):
            for cy in np.arange(-pitch+oy, L+pitch, pitch):
                h += np.where((X-cx)**2+(Y-cy)**2 < rad**2, ht, 0.0)
        h = gaussian_filter(h, 0.8)
    elif family == "hills":
        h += rough(cases._u(r, 0.2, 0.5), 30.0)
        for _ in range(int(r.integers(8, 16))):
            rad = cases._u(r, 40, 110); ht = cases._u(r, 4, 20); cx, cy = r.uniform(-60, L+60, 2); h += ht*np.exp(-((X-cx)**2+(Y-cy)**2)/(2*(rad/2.2)**2))
    return h, X, Y
NEW = ("pillars", "hills")
def build2(c, new_family):
    if c["family"] not in NEW and not new_family:
        return cases.build(c)
    r = np.random.default_rng(c["surf_seed"])
    if new_family: h, X, Y = surface_new(r, c["family"], c["L"])
    else: h, X, Y = cases.make_surface(r, c["family"], c["L"])
    h = h+c["tilt"][0]*X+c["tilt"][1]*Y; R = c["R_sharp"]*c["R_mult"]
    info = afm.setpoint_info(c["k"], c["E"], R, c["F0"], c["Fad"]); Kc, f180 = afm.ki_crit(info["g"], cases.KP_RATIO, 2*np.pi*c["fz"], c["zeta"], c["tau_d"], c["tau_c"])
    return h, dict(g=info["g"], Ki_crit=Kc, f180=f180, d_sp=info["d_sp"])
PROBE = {"speed_mult": 0.5, "gain_mult": 0.7}
def vec_features(f1, f2):
    """Active feature vector: scan 1 robust features + scan 2 selected + log ratios."""
    v = {("a_"+k): f1[k] for k in diag.ROBUST_ORDER}
    for k in ("e_rms_rel", "e_hf", "e_res_frac", "zdrift_total", "zdrift_snr", "peak_R_p10", "z_std", "lag_ratio", "frac_contact_lost"): v["b_"+k] = f2[k]; v["d_"+k] = f2[k]-f1[k]
    return v
def main(split, seed0, n, out):
    rows = []; t0 = time.time(); new = split == "unseen"
    for cause in cases.CAUSES:
        for i in range(n):
            seed = seed0+i; c = cases.draw_case(seed, split, cause)
            if new: c["family"] = ["pillars", "hills"][int(np.random.default_rng(seed).integers(0, 2))]
            h, info = build2(c, new)
            r1 = cases.run(c, h); m1 = cases.metrics(c, h, r1); f1 = diag.features(diag.observe(r1, c))
            r2 = cases.run(c, h, PROBE, seed_off=11); m2 = cases.metrics(c, h, r2); f2 = diag.features(diag.observe(r2, c))
            cref = dict(c); cref.update(cause="none", rho=c["rho_ok"], vmul=1.0, drift=c["drift_bg"], tau_th=0.0, R_mult=1.0); mref = cases.metrics(cref, h, cases.run(cref, h))
            out_ = {"none": m1}
            for nm, act in {"speed_x0.5": {"speed_mult": 0.5}, "gain_x0.5": {"gain_mult": 0.5}, "wait": {"wait": 1800.0}, "new_tip": {"new_tip": True}, "hand": {"Ki_abs": 0.65*info["Ki_crit"]}}.items():
                out_[nm] = cases.metrics(c, h, cases.run(c, h, act))
            rows.append(dict(seed=seed, cause=cause, family=c["family"], f1=f1, f2=f2, vec=vec_features(f1, f2), probe=m2, ref=mref, outcomes=out_))
        print(cause, "done", round(time.time()-t0), "s", flush=True)
    json.dump(rows, open(out, "w"))
if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
