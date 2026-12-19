"""h5: offline F1 on tile 0 only (margin 10 px) for sizing variants."""
import sys, pickle, math, importlib.util
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s2", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try2/skill.py")
s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
n = 1024


def load(seed):
    D = pickle.load(open(LAB + "h1_%d.pkl" % seed, "rb"))
    res = D["res"]; M = np.array(res["image_to_stage"]); px = res["pixel_nm"] * 1e-9; pxn = px * 1e9
    x0, y0 = res["x0y0"]
    T = D["T"]
    for p in T:
        v = np.array([p["x"] - x0 * 1e9, p["y"] - y0 * 1e9])
        p["pix"] = v @ np.linalg.inv(M) / pxn + (n - 1) / 2
        p["asp"] = p["size"]["L"] / p["size"]["d"] if "L" in p["size"] else 1.0
    W = s2._detect(D["preps"][0].astype(float), px)
    R = s2._detect(D["preps"][1].astype(float), px)
    return D, T, W, R, pxn


def f1_of(sel, T, size, asp, pxn):
    # sel: list of (r, c); truth in tile interior
    ps = [p for p in T if size[0] <= p["eqd"] <= size[1] and asp[0] <= p["asp"] <= asp[1] and 10 < p["pix"][0] < n - 10 and 10 < p["pix"][1] < n - 10]
    used = set(); tp = 0
    for r, c in sel:
        for i, p in enumerate(ps):
            if i in used:
                continue
            if math.hypot(p["pix"][0] - r, p["pix"][1] - c) * pxn <= 0.5 * p["eqd"] + 5:
                used.add(i); tp += 1; break
    P = tp / len(sel) if sel else 0.0; Rr = tp / len(ps) if ps else 1.0
    f1 = 2 * P * Rr / (P + Rr) if P + Rr else 0.0
    return len(ps), len(sel), tp, f1


def rod_est(det, infl_w, infl_l, tol_px, pxn, rod_asp=1.6):
    r0, c0, dA, L, Wd, dark, Lx, Wx = det
    t = tol_px * pxn; fl = 1.0 * pxn
    d = max(Wx - infl_w, fl); Ll = max(Lx - infl_l, d)
    eq = (1.5 * d * d * Ll) ** (1 / 3)
    d_lo, d_hi = max(d - t, fl), d + t
    L_lo, L_hi = max(Ll - t, d_lo), Ll + t
    eq_lo = (1.5 * d_lo ** 2 * L_lo) ** (1 / 3); eq_hi = (1.5 * d_hi ** 2 * L_hi) ** (1 / 3)
    return eq, Ll / d, eq_lo, eq_hi, L_lo / d_hi, L_hi / d_lo


def run_variant(D, T, W, R, pxn, label, infl_w, infl_l, tol_px, e_round, tol_round=0.5):
    size = D["params"]["size_nm"]; asp = D["params"]["aspect"]
    sel = []
    for det in W:
        r, c = det[0], det[1]
        if min(r, c, n - 1 - r, n - 1 - c) < 10 or det[3] > 300:
            continue
        asp_blob = det[3] / max(det[4], 1e-6)
        if asp_blob > 1.6:
            eq, a, eq_lo, eq_hi, a_lo, a_hi = rod_est(det, infl_w, infl_l, tol_px, pxn)
        else:
            Dd = max(det[2] - e_round, pxn); t = tol_round * pxn
            eq_lo, eq_hi, a_lo, a_hi = max(Dd - t, pxn), Dd + t, 1.0, 1.0
        if eq_hi < size[0] or eq_lo > size[1] or a_hi < asp[0] or a_lo > asp[1]:
            continue
        sel.append((r, c))
    nt, nf, tp, f1 = f1_of(sel, T, size, asp, pxn)
    print("  %-40s true %3d found %3d matched %3d F1 %.3f" % (label, nt, nf, tp, f1))


def pair_stats(W, R, pxn, lo, hi):
    Wa = np.array([w[:8] for w in W]); Ra = np.array([r[:8] for r in R])
    out = []
    for q in Ra:
        dist = np.hypot(Wa[:, 0] - q[0], Wa[:, 1] - q[1]); j = int(np.argmin(dist))
        if dist[j] < 1.5:
            out.append((Wa[j], q))
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1])
    D, T, W, R, pxn = load(seed)
    lo, hi = D["params"]["size_nm"]
    print("seed", seed, D["params"], "skill e", D["res"]["fringe_inflation_nm"])
    pairs = pair_stats(W, R, pxn, lo, hi)
    # rod pairs
    rp = [(w, q) for w, q in pairs if w[3] / max(w[4], 1e-6) > 1.6 and q[3] / max(q[4], 1e-6) > 1.6]
    if rp:
        ew = np.median([w[7] - q[7] for w, q in rp]); el = np.median([w[6] - q[6] for w, q in rp])
        print("  rod pairs", len(rp), "med dWx %.1f dLx %.1f -> x2.2: %.1f %.1f" % (ew, el, 2.2 * ew, 2.2 * el))
    else:
        ew = el = 0.0
    # round pairs restricted by ref size
    rd = [(w, q) for w, q in pairs if w[3] / max(w[4], 1e-6) <= 1.6 and q[3] / max(q[4], 1e-6) <= 1.6 and q[2] >= 2 * pxn]
    for fr in (0.0, 0.5, 0.7, 1.0):
        sub = [w[2] - q[2] for w, q in rd if q[2] >= fr * lo]
        print("  round pairs with ref dA >= %.1f lo: n=%d med e %.1f" % (fr, len(sub), np.median(sub) if sub else np.nan))
    if D["params"]["aspect"][0] >= 2.0:
        for iw, il, tol in ((0, 0, 0.5), (15, 0, 0.5), (15, 0, 1.0), (15, 0, 1.5), (13, 0, 1.0), (2.2 * ew, 0, 1.0), (2.2 * ew, 0, 1.5), (2.2 * ew, 4, 1.0), (9, 9, 0.5)):
            run_variant(D, T, W, R, pxn, "rod infl_w %.1f infl_l %.1f tol %.1f px" % (iw, il, tol), iw, il, tol, 0.0)
    else:
        for er, tol in ((D["res"]["fringe_inflation_nm"], 0.5), (0, 0.5), (3, 0.5), (5, 0.5), (3, 1.0), (5, 1.0), (5, 1.5), (7, 1.0)):
            run_variant(D, T, W, R, pxn, "round e %.1f tol %.1f px" % (er, tol), 0, 0, 0.5, er, tol)
        for fr in (0.5, 0.7, 1.0):
            sub = [w[2] - q[2] for w, q in rd if q[2] >= fr * lo]
            if len(sub) >= 5:
                e = float(np.median(sub))
                run_variant(D, T, W, R, pxn, "round e(pairs>=%.1f lo)=%.1f tol 1.0" % (fr, e), 0, 0, 0.5, e, 1.0)
