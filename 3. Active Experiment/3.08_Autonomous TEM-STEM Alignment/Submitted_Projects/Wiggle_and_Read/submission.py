"""MIC Hackathon 3, challenge 3.8 (TEM-view kit challenge 2): automatic alignment.

corrector-ronch: measure all axial aberrations from the Ronchigram by "knob wiggling". A small known change of
defocus or stigmator moves every patch of the Ronchigram by u(theta) = H(theta)^-1 * delta * grad P(theta), where
H is the Hessian of the aberration function W. Registering patches between the +delta and -delta Ronchigrams
gives u; H(theta) u = delta * grad P is linear in the ten aberration coefficients (C1, A1, B2, A2, C3, A3), so one
least-squares fit measures them all. The corrector is then set against the estimate, and the loop repeats with
damping until the estimate is small.

tem-focus-stig: TEM-view's CTF fit (as in the public baseline), with the defocus sign checked by a known step,
stigmation, then repeated measurement at the target focus.

align(tem, task) is the only function, because the scorer calls it; the code inside is a flat sequence.
"""
import math
import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

# --- corrector-ronch settings ---
W_PX = 256                 # Ronchigram size (px)
PATCH = 24                 # registration patch (px)
GRID = 12                  # px between patch centres
R_USE = 0.85               # patches whose window stays inside this fraction of the aperture
N_ITER = 34                # measure-and-correct cycles (4 acquisitions each; budget 150)
GAIN_EARLY = 0.8           # fraction of the estimate corrected per cycle, first cycles
GAIN_LATE = 0.3            # later cycles: small steps average out the measurement noise
N_EARLY = 4
N_AVERAGE = 14             # the final knobs are the mean of the last cycles' knobs (averages the noise)
U_TARGET_PX = 3.0          # wanted median patch displacement (px); sets the wiggle size
DELTA0_NM = 2.0            # first wiggle (nm of defocus and of A1)
MAX_SHIFT_PX = 8.0         # patch displacements beyond this are not trusted
# --- tem-focus-stig settings ---
GOOD_FIT = 0.4
SIGN_STEP = 20.0
CTF_BIAS_NM = -0.5         # TEM-view CTF fit reads ~0.5 nm too far underfocus here (bias found in 1.9; size set on dev seeds)


def align(tem, task):
    if task["id"] == "tem-focus-stig":
        target = task["target"]["df_true_nm"]
        start = tem.state()["defocus_nm"]
        found = False
        df = 0.0
        for off in (0, -60, 60, -120, 120):
            tem.set(defocus_nm=start + off)
            r1 = tem.analyze("fit_ctf")["result"]
            knob = tem.state()["defocus_nm"]
            tem.set(defocus_nm=knob + SIGN_STEP)
            r2 = tem.analyze("fit_ctf")["result"]
            tem.set(defocus_nm=knob)
            ok = r1["score"] >= GOOD_FIT and abs(r1["defocus_nm"]) > 25
            df = r1["defocus_nm"]
            ok2 = r2["score"] >= GOOD_FIT and abs(r2["defocus_nm"]) > 25
            if ok2 and abs((r2["defocus_nm"] - df) + SIGN_STEP) < abs((r2["defocus_nm"] - df) - SIGN_STEP):
                df = -df
            if ok:
                found = True
                break
        if not found:
            return
        # go to a defocus where the CTF fit is reliable, then stigmate (repeated measurements)
        tem.set(defocus_nm=tem.state()["defocus_nm"] + (-80 - df))
        last = None
        for _ in range(5):
            r = tem.analyze("fit_ctf")["result"]
            if r["score"] >= GOOD_FIT and abs(r["defocus_nm"]) > 25:
                last = r["defocus_nm"]
                if r["astigmatism_nm"] > 0.3:
                    k = tem.state()["aberrations"]
                    kx = k["A1"] * math.cos(math.radians(2 * k["A1a"]))
                    ky = k["A1"] * math.sin(math.radians(2 * k["A1a"]))
                    a = min(r["astigmatism_nm"], 60)
                    mx = a * math.cos(math.radians(2 * r["astigmatism_deg"]))
                    my = a * math.sin(math.radians(2 * r["astigmatism_deg"]))
                    nx = kx - mx
                    ny = ky - my
                    tem.aberrations(A1=(math.hypot(nx, ny), math.degrees(math.atan2(ny, nx)) / 2 % 180))
        # average several defocus readings near -80 nm, then move to Scherzer focus
        reads = []
        for _ in range(4):
            r = tem.analyze("fit_ctf")["result"]
            if r["score"] >= GOOD_FIT and abs(r["defocus_nm"]) > 25:
                reads.append(r["defocus_nm"])
        if reads:
            last = float(np.median(reads)) - CTF_BIAS_NM
        if last is not None:
            tem.set(defocus_nm=tem.state()["defocus_nm"] + (target - last))
        return

    if task["id"] != "corrector-ronch":
        return

    # --- geometry from the task: the pattern spans +-1.08 x the aperture ---
    ap = task["target"].get("aperture_mrad", 45) * 1e-3
    th_d = ap * 1.08
    rad_px = 2 * th_d / W_PX
    win = np.outer(np.hanning(PATCH), np.hanning(PATCH))
    centres = []
    for cy in range(PATCH, W_PX - PATCH, GRID):
        for cx in range(PATCH, W_PX - PATCH, GRID):
            tx = ((cx + 0.5) / W_PX * 2 - 1) * th_d
            ty = ((cy + 0.5) / W_PX * 2 - 1) * th_d
            if math.hypot(tx, ty) + PATCH * rad_px < R_USE * ap:
                centres.append((cy, cx, tx, ty))

    # --- the knobs: we track them as vectors (n-fold terms at n x angle) ---
    st = tem.state()
    knob = {"C1": float(st["defocus_nm"]), "C3": 0.0}
    ab0 = st["aberrations"]
    for name, n in (("A1", 2), ("B2", 1), ("A2", 3), ("A3", 4)):
        m = ab0[name]
        a = math.radians(n * ab0[name + "a"])
        knob[name] = np.array([m * math.cos(a), m * math.sin(a)])
    cs = tem.aberrations()
    knob["C3"] = float(cs.get("Cs_knob_um", 0.0))
    delta = DELTA0_NM
    history = []

    for it in range(N_ITER):
        # --- four Ronchigrams: defocus +-delta, stigmator (x) +-delta ---
        pats = []
        for which in ("C1", "A1"):
            for sgn in (1.0, -1.0):
                if which == "C1":
                    tem.set(defocus_nm=knob["C1"] + sgn * delta)
                    v = knob["A1"]
                else:
                    tem.set(defocus_nm=knob["C1"])
                    v = knob["A1"] + np.array([sgn * delta, 0.0])
                tem.aberrations(A1=(float(np.hypot(*v)), float(math.degrees(math.atan2(v[1], v[0])) / 2 % 180)))
                pats.append(tem.acquire().arrays["pattern"].astype(float))
        v = knob["A1"]
        tem.aberrations(A1=(float(np.hypot(*v)), float(math.degrees(math.atan2(v[1], v[0])) / 2 % 180)))
        tem.set(defocus_nm=knob["C1"])

        # --- patch displacements between the +delta and -delta patterns ---
        rows_a = []
        rows_b = []
        wts = []
        mags = []
        for cy, cx, tx, ty in centres:
            x = tx
            y = ty
            hs = [np.array([[1, 0], [0, 1]]), np.array([[1, 0], [0, -1]]), np.array([[0, 1], [1, 0]]),
                  np.array([[6 * x, 2 * y], [2 * y, 2 * x]]), np.array([[2 * y, 2 * x], [2 * x, 6 * y]]),
                  np.array([[2 * x, -2 * y], [-2 * y, -2 * x]]), np.array([[2 * y, 2 * x], [2 * x, -2 * y]]),
                  np.array([[3 * x * x + y * y, 2 * x * y], [2 * x * y, x * x + 3 * y * y]]),
                  np.array([[3 * x * x - 3 * y * y, -6 * x * y], [-6 * x * y, 3 * y * y - 3 * x * x]]),
                  np.array([[6 * x * y, 3 * x * x - 3 * y * y], [3 * x * x - 3 * y * y, -6 * x * y]])]
            grads = [np.array([x, y]), np.array([x, -y])]
            for j in range(2):
                ref = pats[2 * j][cy - PATCH // 2:cy + PATCH // 2, cx - PATCH // 2:cx + PATCH // 2]
                if ref.std() <= 0:
                    continue
                ref = (ref - ref.mean()) * win
                tot = np.zeros(2)
                err = 1.0
                for _ in range(5):
                    big = pats[2 * j + 1][cy - PATCH:cy + PATCH, cx - PATCH:cx + PATCH]
                    sh = ndi.shift(big, tot, order=3, mode="nearest")
                    mov = sh[PATCH // 2:PATCH // 2 + PATCH, PATCH // 2:PATCH // 2 + PATCH]
                    mov = (mov - mov.mean()) * win
                    s, err, _ = phase_cross_correlation(ref, mov, upsample_factor=20, normalization=None)
                    tot = tot + s
                    if np.hypot(*s) < 0.05 or np.hypot(*tot) > MAX_SHIFT_PX:
                        break
                if np.hypot(*tot) > MAX_SHIFT_PX or not np.isfinite(err):
                    continue
                u = np.array([-tot[1], -tot[0]]) * rad_px      # (x, y) in rad, + to - pattern
                cols = np.array([h @ u for h in hs]).T
                rows_a.append(cols[0])
                rows_a.append(cols[1])
                g = grads[j] * (2 * delta * 10.0)               # A
                rows_b.append(g[0])
                rows_b.append(g[1])
                w = max(1.0 - err, 0.05)
                wts.append(w)
                wts.append(w)
                mags.append(np.hypot(*tot))
        if len(rows_b) < 40:
            delta = delta * 2.0
            continue
        A = np.array(rows_a)
        b = np.array(rows_b)
        wv = np.sqrt(np.array(wts))
        # sign convention (checked on a pure-defocus twin series): with the +delta pattern as reference,
        # the -delta pattern is displaced by u = H^-1 (2 delta grad P), so H u = b
        coef = np.linalg.lstsq(A * wv[:, None], b * wv, rcond=None)[0]
        # robust second pass: drop the worst 20 % of equations
        res = np.abs(A @ coef - b) * wv
        keep = res < np.quantile(res, 0.8)
        coef = np.linalg.lstsq(A[keep] * wv[keep, None], b[keep] * wv[keep], rcond=None)[0]

        gain = GAIN_EARLY if it < N_EARLY else GAIN_LATE
        # --- correct: knob -= gain * estimate (A -> nm for C1, A1, B2, A2; A -> um for C3, A3) ---
        knob["C1"] = knob["C1"] - gain * coef[0] / 10.0
        knob["A1"] = knob["A1"] - gain * coef[1:3] / 10.0
        knob["B2"] = knob["B2"] - gain * coef[3:5] / 10.0
        knob["A2"] = knob["A2"] - gain * coef[5:7] / 10.0
        knob["C3"] = knob["C3"] - gain * coef[7] / 1e4
        knob["A3"] = knob["A3"] - gain * coef[8:10] / 1e4
        tem.set(defocus_nm=float(knob["C1"]))
        abset = {}
        for name, n in (("A1", 2), ("B2", 1), ("A2", 3), ("A3", 4)):
            v = knob[name]
            abset[name] = (float(np.hypot(*v)), float(math.degrees(math.atan2(v[1], v[0])) / n % (360 / n)))
        tem.aberrations(Cs_um=float(knob["C3"]), **abset)
        if it >= N_ITER - N_AVERAGE:
            history.append({k: np.array(v, dtype=float).copy() for k, v in knob.items()})
        med = float(np.median(mags)) if mags else 0.0
        print("iter", it, "delta %.2f" % delta, "median shift %.2f px" % med,
              "est C1 %.1f nm A1 %.1f B2 %.0f A2 %.0f nm C3 %.2f A3 %.2f um" % (
                  coef[0] / 10, np.hypot(*coef[1:3]) / 10, np.hypot(*coef[3:5]) / 10,
                  np.hypot(*coef[5:7]) / 10, coef[7] / 1e4, np.hypot(*coef[8:10]) / 1e4), flush=True)
        # --- wiggle size: keep the patch displacements near the target ---
        if med > 0:
            delta = float(np.clip(delta * U_TARGET_PX / med, 0.2, 20.0))

    # --- final setting: average of the last cycles' knob positions ---
    if history:
        for k in knob:
            knob[k] = np.mean([h[k] for h in history], axis=0)
        tem.set(defocus_nm=float(knob["C1"]))
        abset = {}
        for name, n in (("A1", 2), ("B2", 1), ("A2", 3), ("A3", 4)):
            v = knob[name]
            abset[name] = (float(np.hypot(*v)), float(math.degrees(math.atan2(v[1], v[0])) / n % (360 / n)))
        tem.aberrations(Cs_um=float(knob["C3"]), **abset)
