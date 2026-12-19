"""Angle-resolved MD thresholds E_d(theta, phi) -> knock-on cross-section of a C next to Si -> predicted Si jump probability
per frame, compared with the movie (dynamics.json). Reads md_thr_<case>_<p|m>[_t<theta>_f<phi>].json from md_threshold.py.
The beam can hit the sample from either side, so +z and -z kicks are averaged 50/50. Inactive directions (nothing at the
upper bracket) enter with their lower bound, so a cross-section using them is an upper bound."""
import glob, json, os, sys, numpy as np
from mf import sigma_dir_thermal, sigma_thermal, emax
kB = 8.617e-5; VRMS = np.sqrt(kB * 300 * 1.602e-19 / (12.011 * 1.6605e-27)); E0, Z, M = 1e5, 6, 12.011
def load_tab(files, off=0.0, scale=1.0):
    """md_thr_*.json files -> {(sgn, theta, phi): (lo, hi or None)}, every threshold scaled by scale, then shifted by off (eV)."""
    tab = {}
    for f in files:
        r = json.load(open(f)); tab[(r["dir"], r.get("theta", 0.0), r.get("phi", 0.0))] = tuple(None if v is None else v * scale + off for v in r["threshold"])
    return tab
def make_fn(tab, sgn, iso=False):
    pts = {(t, p): (lo if hi is None else 0.5 * (lo + hi)) for (s, t, p), (lo, hi) in tab.items() if s == sgn}
    if (0.0, 0.0) not in pts: return None
    e0 = pts[(0.0, 0.0)]
    if iso or len(pts) == 1: return lambda th, ph: e0  # no angle data for this side: isotropic fallback
    thg = sorted({t for t, _ in pts}); phg = sorted({p for t, p in pts if t > 0}) or [0.0]
    def grid(t, p):  # value at a grid node; theta = 0 has no azimuth; a missing node falls back to the nearest phi
        if t == 0: return e0
        have = [q for q in phg if (t, q) in pts]
        return pts[(t, min(have, key=lambda q: abs(q - p)))] if have else np.inf
    def fn(th, ph):
        ph = abs(((ph + 180) % 360) - 180)  # mirror symmetry phi <-> -phi about the C-Si line
        th = min(th, thg[-1])  # beyond the sampled cone: hold the outermost ring (sample up to ~30 deg, where T < 16.6 eV)
        i = np.searchsorted(thg, th, side="right") - 1; j = min(i + 1, len(thg) - 1)
        wt = 0.0 if j == i else (th - thg[i]) / (thg[j] - thg[i])
        def at_t(t):
            if len(phg) == 1: return grid(t, phg[0])
            k = np.clip(np.searchsorted(phg, ph, side="right") - 1, 0, len(phg) - 2); wp = (ph - phg[k]) / (phg[k + 1] - phg[k])
            return (1 - wp) * grid(t, phg[k]) + wp * grid(t, phg[k + 1])
        return (1 - wt) * at_t(thg[i]) + wt * at_t(thg[j])
    return fn
if __name__ == "__main__":
    case = sys.argv[1] if len(sys.argv) > 1 else "si_nb"
    OFF = float(os.environ.get("EOFFSET", 0))  # eV added to every MD threshold (e.g. measured minus MACE pristine E_d)
    SCALE = float(os.environ.get("ESCALE", 1))  # factor on every MD threshold (e.g. measured / model pristine E_d), applied before EOFFSET
    tab = load_tab(glob.glob(f"md_thr_{case}_[pm]*.json"), OFF, SCALE)  # (sgn, theta, phi) -> (lo, hi or None)
    if not tab: sys.exit(f"no md_thr_{case}_*.json yet")
    print(f"{'dir':>4} {'theta':>6} {'phi':>5}  threshold (eV)   E_max cos^2(theta) at v=0")
    for (s, t, p), (lo, hi) in sorted(tab.items()):
        print(f"{s:+4d} {t:6g} {p:5g}  " + (f"{lo:5.2f}-{hi:5.2f}" if hi is not None else f"  > {lo:5.2f}  ") + f"      {emax(E0, M) * np.cos(np.radians(t)) ** 2:5.2f}")
    dyn = json.load(open("dynamics.json")); DOSE = dyn["dose_e_per_A2_frame"]
    obs = {k.split(": ")[1]: v for k, v in dyn["results"].items() if k.startswith("3f:")}
    out = {}
    fallback = []
    for label, iso in [("theta=0 only (isotropic E_d)", True), ("angle-resolved", False)]:
        sig = {}
        for sgn in (1, -1):
            fn = make_fn(tab, sgn, iso)
            if fn is not None: sig[sgn] = sigma_dir_thermal(E0, Z, M, fn, VRMS)
            if not iso and fn is not None and not any(s == sgn and t > 0 for s, t, _ in tab): fallback.append(sgn)
        if not sig: continue
        s_c = np.mean(list(sig.values()))  # barn per C neighbour, beam side averaged
        p = 1 - np.exp(-3 * s_c * 1e-8 * DOSE)  # 3 C neighbours per 3-fold Si
        out[label] = dict(sigma_C_b={str(k): v for k, v in sig.items()}, sigma_C_mean_b=s_c, p_jump_pred=p, sides=sorted(sig))
        print(f"\n{label}: sigma per C neighbour " + ", ".join(f"{'+z' if k > 0 else '-z'} {v:.2f} b" for k, v in sig.items())
              + f"; mean {s_c:.2f} b -> predicted p(jump or loss)/frame per 3-fold Si = {p:.3f}" + ("" if len(sig) == 2 else "  (one side only)")
              + ("" if iso or not fallback else f"  [no angle data for {', '.join('+z' if k > 0 else '-z' for k in fallback)}: isotropic there]"))
    for name, r in obs.items():
        print(f"  observed {name:32s} p = {r['p']:.3f} ({r['p68'][0]:.3f}-{r['p68'][1]:.3f}); sigma per C = {r['sigma_si_b'] / 3:.2f} b")
    json.dump(dict(case=case, offset_eV=OFF, scale=SCALE, table={f"{s:+d}_t{t:g}_f{p:g}": v for (s, t, p), v in tab.items()}, prediction=out),
              open(f"ed_angle_{case}" + (f"_off{OFF:g}" if OFF else "") + (f"_x{SCALE:g}" if SCALE != 1 else "") + ".json", "w"), indent=1)
